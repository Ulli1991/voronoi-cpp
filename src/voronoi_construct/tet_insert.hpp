#pragma once

#include "exact_predicates.hpp"
#include "neighbor_search.hpp"
#include "shell_voronoi_warp.hpp"
#include "tet_flips.hpp"
#include "tet_mesh.hpp"
#include "tet_repair.hpp"
#include "tet_start.hpp"

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

// Idea D prototype (docs/ideas.md): the exact start built Delaunay-first, as gDel3D (Cao et al. 2014) on a torus.
// A coarse subset is built by clipping (tet_start), the other particles go in by rounds of 1-4 splits, one per
// tetrahedron, each round made Delaunay again by tet_repair's exact flips; tet_start::check decides at the end.
namespace tet_insert {

namespace ep = exact_predicates;

// One insertion round. Used by: Stats.
struct Round {
    int inserted = 0, left = 0, degenerate = 0, flip_rounds = 0, stuck = 0, host_stuck = 0;
    long long walk_steps = 0, flips = 0, host_rebuilds = 0;
};

// What build() did, with phase times in ms (fenced). Used by: voronoi::Mesh<3>::rebuild, dfirst_bench.
struct Stats {
    bool exact = false;
    int coarse = 0, rounds = 0, stuck = 0, left = 0;
    long long tets = 0, flips = 0, flip_rounds = 0, walk_steps = 0;
    long long host_rebuilds = 0;
    double coarse_ms = 0, locate_ms = 0, split_ms = 0, flip_ms = 0, host_ms = 0, finish_ms = 0;
    std::vector<Round> per_round;
};

namespace detail {

// Fences and adds the time since `timer` started to `ms`, then restarts it. Used by: build.
template <class ExecSpace>
void lap(const ExecSpace& exec, Kokkos::Timer& timer, double& ms) {
    exec.fence();
    ms += timer.seconds() * 1e3;
    timer.reset();
}

// The exact Delaunay tetrahedra of the particles `sub` (ascending ids, so ties break as for all particles) by
// clipping and tet_start, written with the particles' own ids. Returns whether the start was exact. Used by: build.
template <class ExecSpace, class X>
bool coarse_mesh(const ExecSpace& exec, const X& x, const ep::Box& box,
                 const Kokkos::View<int*, typename ExecSpace::memory_space>& sub,
                 tet_mesh::Mesh<typename ExecSpace::memory_space>& mesh) {
    using Memory = typename ExecSpace::memory_space;
    const int m = static_cast<int>(sub.extent(0));
    tet_mesh::Points4<Memory> y(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_insert_sub_x")), m);
    Kokkos::parallel_for(
        "tet_insert::sub_x", Kokkos::RangePolicy<ExecSpace>(exec, 0, m), KOKKOS_LAMBDA(int j) {
            for (int a = 0; a < 3; ++a) y(j, a) = x(sub(j), a);
            y(j, 3) = 0;
        });
    neighbor_search::CellList<ExecSpace> list;
    neighbor_search::configure(list, m, box, std::cbrt(box.volume() / m));
    neighbor_search::build(exec, list, y);
    const auto grid = shell_voronoi::make_grid(list);
    auto cells = shell_voronoi::Cells<Memory>::with_rings(m, 64LL * m);
    shell_voronoi::construct_warp(exec, grid, cells);
    tet_start::Stats s = tet_start::build(exec, grid, cells, mesh);
    if (!s.exact && cells.needed() > cells.capacity()) {
        cells = shell_voronoi::Cells<Memory>::with_rings(m, cells.needed() + cells.needed() / 16);
        shell_voronoi::construct_warp(exec, grid, cells);
        s = tet_start::build(exec, grid, cells, mesh);
    }
    if (!s.exact) return false;
    const auto vertex = mesh.vertex;
    Kokkos::parallel_for(
        "tet_insert::global_ids", Kokkos::RangePolicy<ExecSpace>(exec, 0, vertex.extent(0)), KOKKOS_LAMBDA(int t) {
            for (int k = 0; k < 4; ++k) vertex(t, k) = sub(vertex(t, k));
        });
    return true;
}

// A float's bits as an unsigned order key (non-negative floats only). Used by: build (locate).
KOKKOS_INLINE_FUNCTION std::uint32_t float_key(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// The slot of child k of split w of tetrahedron t: t itself for k = 0, else appended after the `count` slots in use.
KOKKOS_INLINE_FUNCTION int slot(int count, int w, int k, int t) { return k == 0 ? t : count + 3 * w + k - 1; }

}  // namespace detail

// The Delaunay tetrahedralization of positions x (snapped, n rows) in `box`, as tet_start::build gives it: `mesh` gets
// vertex, adjacent and edges, compact. `order` is a spatial order of the particles (the cell list's slots); every
// `stride`-th of them forms the coarse mesh. Not exact (stats.exact false) if flips stick or particles stay out.
template <class ExecSpace, class X>
Stats build(const ExecSpace& exec, const X& x, const ep::Box& box,
            const Kokkos::View<int*, typename ExecSpace::memory_space>& order, int stride,
            tet_mesh::Mesh<typename ExecSpace::memory_space>& mesh) {
    using Memory = typename ExecSpace::memory_space;
    using Range = Kokkos::RangePolicy<ExecSpace>;
    using Ints = Kokkos::View<int*, Memory>;
    const int n = static_cast<int>(x.extent(0));
    Stats stats;
    Kokkos::Timer timer;
    // The coarse subset: every stride-th slot, listed by ascending id so ties break as for all particles. Halved
    // while its mesh is refused (too few particles across a cluster).
    Ints slot_of("tet_insert_slot_of", n), flag("tet_insert_flag", n), sub, todo, rest;
    tet_mesh::Mesh<Memory> m0;
    int m = 0;
    for (;; stride /= 2) {
        if (stride < 2) return stats;
        Kokkos::parallel_for(
            "tet_insert::subset", Range(exec, 0, n), KOKKOS_LAMBDA(int q) {
                slot_of(order(q)) = q;
                flag(order(q)) = q % stride == 0;
            });
        Kokkos::parallel_reduce(
            "tet_insert::count", Range(exec, 0, n), KOKKOS_LAMBDA(int i, int& c) { c += flag(i); }, m);
        sub = Ints(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_insert_sub")), m);
        todo = Ints(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_insert_todo")), n - m);
        const auto sub_ = sub, todo_ = todo;
        Kokkos::parallel_scan(
            "tet_insert::lists", Range(exec, 0, n), KOKKOS_LAMBDA(int i, int& at, bool last) {
                if (flag(i)) {
                    if (last) sub_(at) = i;
                    ++at;
                } else if (last) {
                    todo_(i - at) = i;
                }
            });
        stats.coarse = m;
        if (detail::coarse_mesh(exec, x, box, sub, m0)) break;
    }
    rest = Ints(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_insert_rest")), n - m);
    sub = {};
    const int start_tets = static_cast<int>(m0.vertex.extent(0));
    auto s = tet_repair::prepare(exec, x, box, m0, 7 * n + n / 4 + start_tets, n / 4 + 1024);
    detail::lap(exec, timer, stats.coarse_ms);

    // Per particle: the tetrahedron it was found in (-1: none yet; -2: inserted). Per slot: the vote of the particles
    // found in it, and which split of this round took it (-1: none).
    Ints where("tet_insert_where", n), inc("tet_insert_inc", n), counter("tet_insert_counter", 1);
    Kokkos::parallel_for(
        "tet_insert::where", Range(exec, 0, n), KOKKOS_LAMBDA(int i) { where(i) = flag(i) ? -2 : -1; });
    flag = {};
    Kokkos::View<unsigned long long*, Memory> vote("tet_insert_vote", s.alive.extent(0));
    Ints split_by("tet_insert_split_by", s.alive.extent(0));
    Kokkos::deep_copy(exec, split_by, -1);
    Ints winners("tet_insert_winners", n - m), old_t("tet_insert_old_t", n - m);
    Kokkos::View<int* [4], Kokkos::LayoutRight, Memory> old_v("tet_insert_old_v", n - m),
        old_a("tet_insert_old_a", n - m);
    auto host = Kokkos::create_mirror_view(counter);
    int left = n - m;
    while (left > 0) {
        Round round;
        if (vote.extent(0) < s.alive.extent(0)) {  // the repair grew the tetrahedra
            const int before = static_cast<int>(vote.extent(0)), grown = static_cast<int>(s.alive.extent(0));
            Kokkos::resize(vote, grown);
            Kokkos::resize(split_by, grown);
            const auto by = split_by;
            Kokkos::parallel_for("tet_insert::grow", Range(exec, before, grown), KOKKOS_LAMBDA(int t) { by(t) = -1; });
        }
        const auto point = s.point;
        const auto alive = s.alive;
        const auto vertex = m0.vertex;
        const auto adjacent = m0.adjacent;
        const auto edges = m0.edges;
        const auto st = s;
        const auto mt = m0;
        const int count = s.count;
        // 1. Locate: a visibility walk (exact orientations, a random face order against cycles) from a tetrahedron
        // of an inserted particle near in slot order; a particle strictly inside votes, the one nearest the centroid winning.
        Kokkos::parallel_for(
            "tet_insert::incident", Range(exec, 0, count), KOKKOS_LAMBDA(int t) {
                if (!alive(t)) return;
                for (int k = 0; k < 4; ++k) inc(vertex(t, k)) = t;
            });
        Kokkos::deep_copy(exec, Kokkos::subview(vote, std::make_pair(0, count)), ~0ull);
        Kokkos::deep_copy(exec, counter, 0);
        const auto listed = todo;
        Kokkos::parallel_reduce(
            "tet_insert::locate", Range(exec, 0, left),
            KOKKOS_LAMBDA(int j, long long& steps, int& flat) {
                const int i = listed(j);
                // From the nearest inserted particle before i in slot order (every run starts with a coarse one).
                int q = slot_of(i);
                while (where(order(q)) != -2) --q;
                int t = inc(order(q));
                unsigned turn = static_cast<unsigned>(i) * 2654435761u;
                int zero = 0;
                for (int walk = 0; walk < 1000000; ++walk) {
                    int next = -1;
                    zero = 0;
                    turn = turn * 1664525u + 1013904223u;
                    for (int c = 0; c < 4 && next < 0; ++c) {
                        const int k = (c + static_cast<int>(turn >> 30)) & 3;
                        int w[4] = {vertex(t, 0), vertex(t, 1), vertex(t, 2), vertex(t, 3)};
                        w[k] = i;
                        const int o = ep::orient(point, w);
                        if (o < 0) next = adjacent(t, k);
                        zero += o == 0;
                    }
                    if (next < 0) break;
                    t = next;
                    ++steps;
                }
                where(i) = t;
                if (zero > 0) {
                    ++flat;
                    return;
                }
                const ep::Offset o1 = ep::offset(point, vertex(t, 0), vertex(t, 1)),
                                 o2 = ep::offset(point, vertex(t, 0), vertex(t, 2)),
                                 o3 = ep::offset(point, vertex(t, 0), vertex(t, 3)),
                                 op = ep::offset(point, vertex(t, 0), i);
                double d2 = 0;
                for (int a = 0; a < 3; ++a) {
                    const double d = double(op[a]) - 0.25 * (double(o1[a]) + double(o2[a]) + double(o3[a]));
                    d2 += d * d;
                }
                Kokkos::atomic_min(&vote(t), static_cast<unsigned long long>(detail::float_key(float(d2))) << 32 |
                                                 static_cast<std::uint32_t>(i));
            },
            round.walk_steps, round.degenerate);
        Kokkos::parallel_for(
            "tet_insert::winners", Range(exec, 0, left), KOKKOS_LAMBDA(int j) {
                const int i = listed(j), t = where(i);
                if (vote(t) != ~0ull && static_cast<int>(vote(t) & 0xffffffffull) == i)
                    winners(tet_mesh::claim(&counter(0), 1)) = i;
            });
        Kokkos::deep_copy(exec, host, counter);
        exec.fence();
        const int won = host(0);
        detail::lap(exec, timer, stats.locate_ms);
        round.inserted = won;
        if (won == 0) {
            stats.left = left;
            break;
        }
        // 2. Split: winner w's tetrahedron t becomes T_k = t with corner k replaced by p, k = 0..3 (T_0 in t's slot,
        // the others appended), all listed dirty. Then each outer face is joined to the old neighbour, or to its
        // child holding the face if that neighbour split too.
        if (count + 3 * won > static_cast<int>(s.alive.extent(0))) {
            tet_repair::reserve(m0, s, count + 3 * won + (count + 3 * won) / 8);
            continue;  // views changed: locate again (the votes are lost)
        }
        Kokkos::deep_copy(exec, Kokkos::subview(s.counters, tet_repair::counter::listed), 0);
        const auto by = split_by;
        Kokkos::parallel_for(
            "tet_insert::split", Range(exec, 0, won), KOKKOS_LAMBDA(int w) {
                const int p = winners(w), t = where(p);
                int v[4];
                for (int k = 0; k < 4; ++k) {
                    v[k] = vertex(t, k);
                    old_v(w, k) = v[k];
                    old_a(w, k) = adjacent(t, k);
                }
                old_t(w) = t;
                by(t) = w;
                where(p) = -2;
            });
        Kokkos::parallel_for(
            "tet_insert::write", Range(exec, 0, won), KOKKOS_LAMBDA(int w) {
                const int p = winners(w), t = old_t(w);
                for (int k = 0; k < 4; ++k) {
                    const int u = detail::slot(count, w, k, t);
                    for (int c = 0; c < 4; ++c) {
                        vertex(u, c) = c == k ? p : old_v(w, c);
                        adjacent(u, c) = c == k ? -1 : detail::slot(count, w, c, t);
                    }
                    edges(u) = 0;
                    alive(u) = 1;
                }
            });
        Kokkos::parallel_for(
            "tet_insert::join", Range(exec, 0, won), KOKKOS_LAMBDA(int w) {
                const int t = old_t(w);
                int v[4];
                for (int k = 0; k < 4; ++k) v[k] = old_v(w, k);
                for (int k = 0; k < 4; ++k) {
                    const int mine = detail::slot(count, w, k, t), u = old_a(w, k);
                    int face[3];
                    tet_mesh::sorted_face(v, k, face);
                    const int w2 = by(u);
                    if (w2 >= 0) {
                        int far = 0;
                        for (int c = 0; c < 4; ++c) {
                            const int q = old_v(w2, c);
                            if (q != face[0] && q != face[1] && q != face[2]) far = c;
                        }
                        adjacent(mine, k) = detail::slot(count, w2, far, old_t(w2));
                    } else {
                        adjacent(mine, k) = u;
                        adjacent(u, tet_mesh::opposite(mt, u, face)) = mine;
                    }
                }
                for (int k = 0; k < 4; ++k) tet_repair::detail::mark(st, detail::slot(count, w, k, t));
            });
        Kokkos::parallel_for("tet_insert::unsplit", Range(exec, 0, won), KOKKOS_LAMBDA(int w) { by(old_t(w)) = -1; });
        s.count = count + 3 * won;
        detail::lap(exec, timer, stats.split_ms);
        // 3. Flip to Delaunay; the particles still out are listed for the next round.
        const tet_repair::Stats r = tet_repair::repair(exec, m0, s);
        round.flips = r.flips23 + r.flips32;
        round.flip_rounds = static_cast<int>(r.rounds);
        round.stuck = r.stuck + (r.unfinished ? 1 : 0);
        detail::lap(exec, timer, stats.flip_ms);
        // Batches can leave triangles no 2-3 or 3-2 flip repairs (one insertion never does): the host fallback, up
        // to one stuck entry per 500 particles (past that it takes seconds: the caller clips instead).
        round.host_stuck = r.unfinished ? 1 : r.stuck;
        if (r.stuck > 0 && !r.unfinished && r.stuck <= n / 500) {
            tet_flips::Stats h;
            try {
                h = tet_flips::finish(exec, m0, s, 1LL << 22);
            } catch (const std::exception&) {
                h.stuck = 1;
            }
            round.host_rebuilds = h.rebuilt;
            round.flips += h.flips23 + h.flips32;
            stats.host_rebuilds += h.rebuilt;
            round.host_stuck = h.stuck;
            detail::lap(exec, timer, stats.host_ms);
        }
        int kept = 0;
        Kokkos::parallel_scan(
            "tet_insert::rest", Range(exec, 0, left),
            KOKKOS_LAMBDA(int j, int& at, bool last) {
                if (where(listed(j)) == -2) return;
                if (last) rest(at) = listed(j);
                ++at;
            },
            kept);
        std::swap(todo, rest);
        left = kept;
        round.left = left;
        stats.per_round.push_back(round);
        ++stats.rounds;
        stats.flips += round.flips;
        stats.flip_rounds += round.flip_rounds;
        stats.walk_steps += round.walk_steps;
        stats.stuck += round.stuck;
        if (round.host_stuck > 0) {
            stats.left = left;
            return stats;
        }
    }
    if (left > 0) return stats;
    // 4. Compact the live tetrahedra, number the edges (tet_mesh::represent) and check exactly (tet_start::check).
    const int count = s.count;
    Ints renumber(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_insert_renumber")), count);
    const auto alive = s.alive;
    int tets = 0;
    Kokkos::parallel_scan(
        "tet_insert::renumber", Range(exec, 0, count),
        KOKKOS_LAMBDA(int t, int& at, bool last) {
            if (!alive(t)) return;
            if (last) renumber(t) = at;
            ++at;
        },
        tets);
    mesh = tet_mesh::Mesh<Memory>{};
    mesh.vertex =
        tet_mesh::Quads<Memory>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_vertex")), tets);
    mesh.adjacent =
        tet_mesh::Quads<Memory>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_adjacent")), tets);
    mesh.edges = Kokkos::View<std::uint8_t*, Memory>("tet_edges", tets);
    {
        const auto vertex = m0.vertex;
        const auto adjacent = m0.adjacent;
        const auto out = mesh;
        Kokkos::parallel_for(
            "tet_insert::compact", Range(exec, 0, count), KOKKOS_LAMBDA(int t) {
                if (!alive(t)) return;
                const int r = renumber(t);
                for (int k = 0; k < 4; ++k) {
                    out.vertex(r, k) = vertex(t, k);
                    out.adjacent(r, k) = renumber(adjacent(t, k));
                }
            });
    }
    m0 = tet_mesh::Mesh<Memory>{};
    const auto point = s.point;
    s = tet_repair::State<Memory>{};
    tet_mesh::represent(exec, mesh);
    Ints marked("tet_insert_marked", n);
    const tet_start::Report check = tet_start::check(exec, mesh, point, tets, marked);
    stats.tets = tets;
    stats.exact = check.ok();
    detail::lap(exec, timer, stats.finish_ms);
    return stats;
}

}  // namespace tet_insert
