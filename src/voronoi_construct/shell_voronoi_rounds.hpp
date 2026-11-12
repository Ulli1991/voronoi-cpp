#pragma once

#include "shell_voronoi_warp.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// Clipping in rounds (3D, CUDA): a gather kernel lists the candidates of every active cell, a clip kernel clips them
// and keeps the polyhedron in device memory until the cell is certified; a third walks the faces. A prototype, chosen
// by VORONOI_CLIP (docs/measurements.md); construct_warp calls it, and overflow cells go to the thread kernel.
namespace shell_voronoi {
namespace rounds {

// Round 0 lists the `first` stencil entries (the 3x3x3 block); a later round ends with the batch of 32 grid cells
// that brings its list to `take`. Design 1 (split) is take = list capacity, design 2 (wavefront) a small take.
struct Plan {
    int first = 27;
    int take = 1 << 30;
    int capacity = 128;   // list entries per cell
    int balls = 1;        // after round 0: 0 lists by 2R, 1 also by the box of the balls (R8), 2 by the balls (P1)
    int chunk = 1 << 20;  // cells per chunk: the state takes about 4 KB a cell
    bool stats = false;   // print reads, clips and rounds per cell
    bool block = true;    // round 0 certifies cells whose vertex balls lie inside the 3x3x3 block
    bool apart = true;    // the face walk and outputs in a kernel of their own
};

// Walk state of a cell between rounds.
enum Walk : int {
    walking = 0,
    walked = 1,     // certified: no unlisted particle can cut the cell
    unwalked = 2,   // the coarsest level ended uncertified
    finished = 4,   // written to Cells (ok or not)
    to_finish = 5,  // done, stored for the finish kernel
    no_balls = 8,   // flag: a cut put a vertex past its kept end, so later rounds list by 2R only
};

// Device state of one chunk, indexed by cell - chunk start. Vertices are stored compacted (slots 0..vertices-1).
template <class MemorySpace>
struct State {
    template <class T>
    using View = Kokkos::View<T, Kokkos::LayoutRight, MemorySpace>;
    View<int*> walk;  // level << 16 | next stencil entry
    View<int*> skip;  // particle rounds of that entry's batch already listed
    View<int*> done;  // Walk
    View<double*> radius2;
    View<int*> planes, vertices, listed, status;
    View<int* [4]> work;  // candidate reads, clips, cuts, rounds
    View<double**> x, y, z;
    View<std::uint32_t**> corner, adjacent;
    View<float**> nx, ny, nz;
    View<int**> neighbour;
    View<long long**> list;  // slot << 6 | packed image
    View<int*> active, next_active;
    View<long long* [2]> faces;  // each persistent warp's open block of the face pool

    State() = default;
    State(int chunk, int capacity, int warps)
        : walk("rounds_walk", chunk),
          skip("rounds_skip", chunk),
          done("rounds_done", chunk),
          radius2("rounds_radius2", chunk),
          planes("rounds_planes", chunk),
          vertices("rounds_vertices", chunk),
          listed("rounds_listed", chunk),
          status("rounds_status", chunk),
          work("rounds_work", chunk),
          x(uninitialized("rounds_x"), chunk, warp::max_vertices),
          y(uninitialized("rounds_y"), chunk, warp::max_vertices),
          z(uninitialized("rounds_z"), chunk, warp::max_vertices),
          corner(uninitialized("rounds_corner"), chunk, warp::max_vertices),
          adjacent(uninitialized("rounds_adjacent"), chunk, warp::max_vertices),
          nx(uninitialized("rounds_nx"), chunk, warp::max_planes),
          ny(uninitialized("rounds_ny"), chunk, warp::max_planes),
          nz(uninitialized("rounds_nz"), chunk, warp::max_planes),
          neighbour(uninitialized("rounds_neighbour"), chunk, warp::max_planes),
          list(uninitialized("rounds_list"), chunk, capacity),
          active("rounds_active", chunk),
          next_active("rounds_next_active", chunk),
          faces("rounds_faces", warps) {}

private:
    static auto uninitialized(const char* label) {
        return Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label));
    }
};

constexpr int cells_per_block = 4;
constexpr int gather_cells_per_block = 8;
constexpr int gather_blocks_per_sm = 4;  // 64 registers: 32 spilled the walk
#if !defined(VORONOI_ROUNDS_BLOCKS)
#define VORONOI_ROUNDS_BLOCKS 5
#endif
constexpr int min_blocks_per_sm = VORONOI_ROUNDS_BLOCKS;  // of the clip kernel: 5 caps at 96 registers

#if defined(KOKKOS_ENABLE_CUDA)
#if defined(__CUDA_ARCH__)
using warp::all_lanes;
using warp::lane;
using warp::lanes;
using warp::per_lane;
#endif

// The vertices of a stored polyhedron, for the ball tests of the gather.
struct Balls {
    double x[warp::max_vertices], y[warp::max_vertices], z[warp::max_vertices];
};

// Lists the next candidates of each active cell (see Plan): the walk of the warp kernel, without clipping, at the
// radius of the stored polyhedron; after round 0 only grid cells and particles that meet a vertex ball.
// Used by: construct.
template <class MemorySpace, bool adaptive, bool cubic>
struct Gather {
    using Member = typename Kokkos::TeamPolicy<Kokkos::Cuda>::member_type;
    Grid<MemorySpace> grid;
    State<MemorySpace> state;
    Stencil<MemorySpace> stencil;
    Kokkos::View<int, MemorySpace> next;
    int begin = 0, count = 0;
    Plan plan;
    bool first_round = true;
    double half_width = 0;

    KOKKOS_FUNCTION void operator()(const Member& member) const {
#if defined(__CUDA_ARCH__)
        auto* base = static_cast<Balls*>(member.team_shmem().get_shmem(gather_cells_per_block * sizeof(Balls)));
        Balls& b = base[member.team_rank()];
        while (true) {
            int taken = 0;
            if (lane() == 0) taken = Kokkos::atomic_fetch_add(&next(), 1);
            const int s = __shfl_sync(all_lanes, taken, 0);
            if (s >= count) return;
            gather(b, state.active(s));
        }
#else
        (void)member;
#endif
    }

#if defined(__CUDA_ARCH__)
    __device__ __forceinline__ void gather(Balls& b, int i) const {
        const int l = lane(), t = begin + i;
        const auto& positions = grid.positions;
        const double* box = grid.box.side;
        const double side[3] = {box[0], box[cubic ? 0 : 1], box[cubic ? 0 : 2]};
        const Vec3 p{positions(t, 0), positions(t, 1), positions(t, 2)};
        const int start_level = adaptive ? int(grid.level(t)) : grid.levels;
        double radius2 = 3 * half_width * half_width;
        int level = start_level, entry = 0, k = 0, flags = 0, skip = 0;
        if (!first_round) {
            radius2 = state.radius2(i);
            level = state.walk(i) >> 16;
            entry = state.walk(i) & 0xffff;
            skip = state.skip(i);
            flags = state.done(i) & no_balls;
            k = flags ? 0 : state.vertices(i);
            __syncwarp(all_lanes);
            for (int m = 0; m < per_lane; ++m) {
                const int v = l + m * lanes;
                if (v < k) {
                    b.x[v] = state.x(i, v);
                    b.y[v] = state.y(i, v);
                    b.z[v] = state.z(i, v);
                }
            }
            __syncwarp(all_lanes);
        }
        const double reach2 = 4 * radius2, radius = Kokkos::sqrt(radius2);
        // P1 margins: later vertices stay within the hull of these up to 2^-14 R (64 cuts' rounding), and the
        // coordinates of a grid cell within 64 eps of the longest side.
        const double slack = 0x1p-14 * radius, mu = 64 * Kokkos::Experimental::epsilon_v<double> *
                                                    Kokkos::max(side[0], Kokkos::max(side[1], side[2]));
        // R8: the box around the balls, a cheap first test for grid cells.
        double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
        if (k > 0) {
            for (int a = 0; a < 3; ++a) lo[a] = hi[a] = -1e300;  // lo holds the negated minimum
            for (int m = 0; m < per_lane; ++m) {
                const int v = l + m * lanes;
                if (v >= k) continue;
                const double w[3] = {b.x[v], b.y[v], b.z[v]};
                const double r = Kokkos::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                for (int a = 0; a < 3; ++a) {
                    lo[a] = Kokkos::max(lo[a], r - w[a]);
                    hi[a] = Kokkos::max(hi[a], w[a] + r);
                }
            }
            const double pad = 0x1p-6 * radius + mu;
            for (int a = 0; a < 3; ++a) {
                lo[a] = -warp::warp_max(lo[a]) - pad;
                hi[a] = warp::warp_max(hi[a]) + pad;
            }
        }
        int home[3], finer = -1;
        if (level < start_level) {
            home_cell<cubic>(p, grid, level + 1, home);
            finer = (home[0] & 1) | (home[1] & 1) << 1 | (home[2] & 1) << 2;
            for (int a = 0; a < 3; ++a) home[a] >>= 1;
        } else {
            home_cell<cubic>(p, grid, level, home);
        }
        int listed = 0, reads = 0, status = walking;
        while (true) {
            const double width = grid.narrowest / (1 << level);
            const int reach = level_reach(level, cubic ? 1 : grid.fewest), entries = stencil.ends(reach);
            // Batches of 32 entries, except round 0's block at the start level: a resumed batch keeps its lanes.
            const int block = level == start_level ? Kokkos::min(entries, Kokkos::min(plan.first, int{lanes})) : 0;
            const int last = first_round ? block : entries;
            bool stop = false;
            for (int end = 0; entry < last; entry = end) {
                end = entry < block ? block : Kokkos::min(entry + int{lanes}, entries);
                if (double(stencil.bound2(entry)) * width * width >= reach2) {
                    status = walked;
                    stop = true;
                    break;
                }
                if (listed >= plan.take) {
                    stop = true;
                    break;
                }
                const int e = entry + l;
                int qb = 0, qe = 0, packed = 0;
                if (e < end) {
                    const int code = stencil.offsets(e);
                    stencil_cell<adaptive, cubic>(grid, level, home, finer, code, p, reach2, qb, qe, packed);
                    if (k > 0 && plan.balls > 0 && qb < qe &&
                        !meets_a_ball(b, plan.balls > 1 ? k : 0, p, home, code, level, lo, hi, mu, radius2))
                        qe = qb;
                }
                const int most = warp::warp_max(qe - qb);
                bool overflow = false;
                for (int r = skip; r < most; ++r) {
                    const int q = qb + r;
                    bool take = false;
                    if (q < qe && q != t) {
                        const Vec3 d{positions(q, 0) + image(packed, 0) * side[0] - p.x,
                                     positions(q, 1) + image(packed, 1) * side[1] - p.y,
                                     positions(q, 2) + image(packed, 2) * side[2] - p.z};
                        const double d2 = dot(d, d);
                        ++reads;
                        take = d2 < reach2;
                        if (take && k > 0 && plan.balls == 1)
                            take = d.x >= lo[0] && d.x <= hi[0] && d.y >= lo[1] && d.y <= hi[1] && d.z >= lo[2] &&
                                   d.z <= hi[2];
                        if (take && k > 0 && plan.balls > 1)
                            take = in_a_ball(b, k, d, 0.5 * d2 - slack * Kokkos::sqrt(d2));
                    }
                    const unsigned taking = __ballot_sync(all_lanes, take);
                    if (listed + __popc(taking) > plan.capacity) {
                        overflow = true;  // the next round resumes at particle round r of this batch
                        skip = r;
                        break;
                    }
                    if (take)
                        state.list(i, listed + __popc(taking & ((1u << l) - 1))) =
                            static_cast<long long>(q) << 6 | packed;
                    listed += __popc(taking);
                }
                if (overflow) {
                    stop = true;
                    break;
                }
                skip = 0;
            }
            if (stop) break;
            if (first_round) break;
            if (reach * width * reach * width >= reach2) {
                status = walked;
                break;
            }
            // Clip what this level listed before a coarser level: the cell may shrink to certify.
            if (listed > 0) break;
            if (!adaptive || level == 2) {
                status = unwalked;
                break;
            }
            finer = (home[0] & 1) | (home[1] & 1) << 1 | (home[2] & 1) << 2;
            for (int a = 0; a < 3; ++a) home[a] >>= 1;
            --level;
            entry = 0;
        }
        reads = warp::warp_sum(reads);
        if (l == 0) {
            state.walk(i) = level << 16 | entry;
            state.skip(i) = skip;
            state.done(i) = status | flags;
            state.listed(i) = listed;
            state.work(i, 0) += reads;
        }
    }

    // Whether particle d lies in the ball of one of the k vertices, with `threshold` = |d|^2 / 2 less the margin.
    __device__ static bool in_a_ball(const Balls& b, int k, const Vec3& d, double threshold) {
        for (int v = 0; v < k; ++v)
            if (d.x * b.x[v] + d.y * b.y[v] + d.z * b.z[v] >= threshold) return true;
        return false;
    }

    // Whether the grid cell at stencil `code` (widened by mu) meets the box [lo, hi] and then a vertex ball.
    __device__ bool meets_a_ball(const Balls& b, int k, const Vec3& p, const int (&home)[3], int code, int level,
                                 const double (&lo)[3], const double (&hi)[3], double mu, double radius2) const {
        const double q[3] = {p.x, p.y, p.z};
        double cell_lo[3], cell_hi[3];
        for (int a = 0; a < 3; ++a) {
            const double w = (cubic ? grid.width[0] : grid.width[a]) / (1 << level);
            cell_lo[a] = (home[a] + ((code >> (4 * a)) & 15) - 8) * w - q[a] - mu;
            cell_hi[a] = cell_lo[a] + w + 2 * mu;
            if (cell_lo[a] > hi[a] || cell_hi[a] < lo[a]) return false;
        }
        if (k == 0) return true;  // the box test only
        // A particle at d, |d| < 2R, cuts nothing if |d - v|^2 > |v|^2 + 4 slack R for every vertex v.
        const double margin2 = 0x1p-12 * radius2;
        for (int v = 0; v < k; ++v) {
            const double w[3] = {b.x[v], b.y[v], b.z[v]};
            double gap2 = 0;
            for (int a = 0; a < 3; ++a) {
                const double g = Kokkos::max(0.0, Kokkos::max(cell_lo[a] - w[a], w[a] - cell_hi[a]));
                gap2 += g * g;
            }
            if (gap2 <= w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + margin2) return true;
        }
        return false;
    }
#endif
};

#if defined(__CUDA_ARCH__)
// Polyhedron c = the stored polyhedron of cell i (vertices in slots 0..k-1, the free slots above on the stack).
// Used by: Clip, Finish.
template <class MemorySpace>
__device__ __forceinline__ void load(warp::Polyhedron& c, const State<MemorySpace>& state, int i, int& planes,
                                     std::uint64_t& live, double& radius2) {
    const int l = lane();
    __syncwarp(all_lanes);  // the previous cell's face walks read these slots
    const int k = state.vertices(i);
    planes = state.planes(i);
    radius2 = state.radius2(i);
    for (int m = 0; m < per_lane; ++m) {
        const int w = l + m * lanes;
        if (w < k) {
            c.x[w] = state.x(i, w);
            c.y[w] = state.y(i, w);
            c.z[w] = state.z(i, w);
            c.corner[w] = state.corner(i, w);
            c.adjacent[w] = state.adjacent(i, w);
        }
        if (w < planes) {
            c.nx[w] = state.nx(i, w);
            c.ny[w] = state.ny(i, w);
            c.nz[w] = state.nz(i, w);
            c.neighbour[w] = state.neighbour(i, w);
        }
        if (w < warp::max_vertices - k) c.free_slots[w] = static_cast<std::uint8_t>(warp::max_vertices - 1 - w);
    }
    live = k >= 64 ? ~std::uint64_t(0) : (std::uint64_t(1) << k) - 1;
    __syncwarp(all_lanes);
}

// Stores polyhedron c as cell i's state, its live vertices renumbered to 0..k-1. Used by: Clip.
template <class MemorySpace>
__device__ __forceinline__ void store(warp::Polyhedron& c, const State<MemorySpace>& state, int i, int planes,
                                      std::uint64_t live, double radius2) {
    const int l = lane();
    __syncwarp(all_lanes);
    for (int m = 0; m < per_lane; ++m) {
        const int w = l + m * lanes;
        if (live >> w & 1) {
            auto rank = [&](int v) { return __popcll(live & ((std::uint64_t(1) << v) - 1)); };
            const int r = rank(w);
            const std::uint32_t a = c.adjacent[w];
            state.x(i, r) = c.x[w];
            state.y(i, r) = c.y[w];
            state.z(i, r) = c.z[w];
            state.corner(i, r) = c.corner[w];
            state.adjacent(i, r) = warp::pack(rank(warp::byte(a, 0)), rank(warp::byte(a, 1)), rank(warp::byte(a, 2)));
        }
        if (w < planes) {
            state.nx(i, w) = c.nx[w];
            state.ny(i, w) = c.ny[w];
            state.nz(i, w) = c.nz[w];
            state.neighbour(i, w) = c.neighbour[w];
        }
    }
    if (l == 0) {
        state.radius2(i) = radius2;
        state.planes(i) = planes;
        state.vertices(i) = __popcll(live);
    }
}
#endif

// Clips each active cell by its list nearest-first, from the starting cube (round 0) or its stored polyhedron, then
// either finishes it (warp::finish) or stores it for the next round.
// Used by: construct.
template <class MemorySpace, bool with_rings, bool finishing>
struct Clip {
    using Member = typename Kokkos::TeamPolicy<Kokkos::Cuda>::member_type;
    Grid<MemorySpace> grid;
    Cells<MemorySpace> out;
    State<MemorySpace> state;
    Stencil<MemorySpace> stencil;
    Kokkos::View<int, MemorySpace> next;
    int begin = 0, count = 0;
    bool first_round = true, block = true;  // block: round 0 lists the 3x3x3 block (Plan::first = 27)
    double half_width = 0, unit = 1, unit2 = 1;

    KOKKOS_FUNCTION void operator()(const Member& member) const {
#if defined(__CUDA_ARCH__)
        auto* base =
            static_cast<warp::Polyhedron*>(member.team_shmem().get_shmem(cells_per_block * sizeof(warp::Polyhedron)));
        warp::Polyhedron& c = base[member.team_rank()];
        const int id = member.league_rank() * cells_per_block + member.team_rank();
        if (lane() == 0) {
            c.face_at = state.faces(id, 0);
            c.face_end = state.faces(id, 1);
        }
        while (true) {
            int taken = 0;
            if (lane() == 0) taken = Kokkos::atomic_fetch_add(&next(), 1);
            const int s = __shfl_sync(all_lanes, taken, 0);
            if (s >= count) break;
            clip_cell(c, state.active(s));
        }
        if (lane() == 0) {
            state.faces(id, 0) = c.face_at;
            state.faces(id, 1) = c.face_end;
        }
#else
        (void)member;
#endif
    }

#if defined(__CUDA_ARCH__)
    // P1's stop after round 0, which listed every particle of the 3x3x3 block around the home cell at `level`: no
    // other particle can cut if every vertex ball lies inside the block (with a margin above rounding).
    __device__ bool balls_in_block(const warp::Polyhedron& c, std::uint64_t live, const Vec3& p, int level,
                                   double radius2) const {
        int home[3];
        home_cell(p, grid, level, home);
        const double q[3] = {p.x, p.y, p.z};
        const double* side = grid.box.side;
        const double pad =
            64 * Kokkos::Experimental::epsilon_v<double> * Kokkos::max(side[0], Kokkos::max(side[1], side[2])) +
            0x1p-30 * Kokkos::sqrt(radius2);
        bool inside = true;
        for (int m = 0; m < per_lane; ++m) {
            const int w = lane() + m * lanes;
            if (!(live >> w & 1)) continue;
            const double v[3] = {c.x[w], c.y[w], c.z[w]};
            const double r = Kokkos::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + pad;
            for (int a = 0; a < 3; ++a) {
                const double width = grid.width[a] / (1 << level);
                inside = inside && v[a] - r > (home[a] - 1) * width - q[a] && v[a] + r < (home[a] + 2) * width - q[a];
            }
        }
        return __all_sync(all_lanes, inside);
    }

    __device__ __forceinline__ void clip_cell(warp::Polyhedron& c, int i) const {
        const int l = lane(), t = begin + i;
        const auto& positions = grid.positions;
        const double* box = grid.box.side;
        const double side[3] = {box[0], box[1], box[2]};
        const Vec3 p{positions(t, 0), positions(t, 1), positions(t, 2)};
        int planes = 0;
        std::uint64_t live = 0;
        double radius2 = 3 * half_width * half_width;
        if (first_round) {
            warp::start_cube(c, half_width, planes, live);
        } else {
            load(c, state, i, planes, live, radius2);
        }
        const int listed = state.listed(i);
        int status = ok, clipped = 0, cuts = 0;
        bool beyond = false;
        for (int from = 0; from < listed && status == ok; from += lanes) {
            const int size = Kokkos::min(int{lanes}, listed - from);
            float key = 3.0e38f;
            int slot = 0x7fffffff, source = l;
            Vec3 d{0, 0, 0};
            if (l < size) {
                const long long entry = state.list(i, from + l);
                slot = static_cast<int>(entry >> 6);
                const int packed = static_cast<int>(entry & 63);
                d = {positions(slot, 0) + image(packed, 0) * side[0] - p.x,
                     positions(slot, 1) + image(packed, 1) * side[1] - p.y,
                     positions(slot, 2) + image(packed, 2) * side[2] - p.z};
                key = static_cast<float>(dot(d, d) * unit2);
            }
            warp::sort_candidates(key, slot, source);
            const Vec3 mine{__shfl_sync(all_lanes, d.x, source), __shfl_sync(all_lanes, d.y, source),
                            __shfl_sync(all_lanes, d.z, source)};
            for (int j = 0; j < size && status == ok; ++j) {
                const float kj = __shfl_sync(all_lanes, key, j);
                if (kj >= 4.0f * static_cast<float>(radius2 * unit2) * 1.0001f) break;
                const int q = __shfl_sync(all_lanes, slot, j);
                const Vec3 dj{__shfl_sync(all_lanes, mine.x, j), __shfl_sync(all_lanes, mine.y, j),
                              __shfl_sync(all_lanes, mine.z, j)};
                const int before = planes;
                status = warp::clip<true>(c, planes, live, radius2, dj, q, unit, &beyond);
                ++clipped;
                cuts += planes > before;
            }
        }
        int done = state.done(i);
        const int flags = (done & no_balls) | (beyond ? no_balls : 0);
        done &= 7;
        bool certified = false;
        if (status == ok) {
            if (done == walked) {
                certified = true;
            } else if (done == unwalked) {
                status = uncertified;
            } else {
                // The cell shrank: the rest of the walk may already lie beyond 2R.
                const int level = state.walk(i) >> 16, entry = state.walk(i) & 0xffff;
                const double width = grid.narrowest / (1 << level);
                const int reach = level_reach(level, grid.fewest), entries = stencil.ends(reach);
                certified = entry < entries ? double(stencil.bound2(entry)) * width * width >= 4.0 * radius2
                                            : reach * width * reach * width >= 4.0 * radius2;
                // Only if round 0 listed the whole block: a full list stops it early.
                if (first_round && block && !certified && entry >= 27)
                    certified = balls_in_block(c, live, p, level, radius2);
            }
        }
        const int reads = state.work(i, 0), all_clipped = state.work(i, 1) + clipped,
                  all_cuts = state.work(i, 2) + cuts, rounds = state.work(i, 3) + 1;
        if ((status != ok || certified) && finishing) {
            warp::finish<with_rings>(c, grid, out, t, planes, live, radius2, status, reads, all_clipped, all_cuts);
            if (l == 0) state.done(i) = finished;
        } else if (status != ok || certified) {
            store(c, state, i, planes, live, radius2);
            if (l == 0) {
                state.done(i) = to_finish;
                state.status(i) = status;
            }
        } else {
            store(c, state, i, planes, live, radius2);
            if (l == 0) state.done(i) = walking | flags;
        }
        if (l == 0) {
            state.work(i, 1) = all_clipped;
            state.work(i, 2) = all_cuts;
            state.work(i, 3) = rounds;
        }
    }
#endif
};

// The face walk and outputs (warp::finish) of the cells the clip kernel stored as done (Plan::apart).
// Used by: construct.
template <class MemorySpace, bool with_rings>
struct Finish {
    using Member = typename Kokkos::TeamPolicy<Kokkos::Cuda>::member_type;
    Grid<MemorySpace> grid;
    Cells<MemorySpace> out;
    State<MemorySpace> state;
    Kokkos::View<int, MemorySpace> next;
    int begin = 0, count = 0;

    KOKKOS_FUNCTION void operator()(const Member& member) const {
#if defined(__CUDA_ARCH__)
        auto* base =
            static_cast<warp::Polyhedron*>(member.team_shmem().get_shmem(cells_per_block * sizeof(warp::Polyhedron)));
        warp::Polyhedron& c = base[member.team_rank()];
        const int id = member.league_rank() * cells_per_block + member.team_rank();
        if (lane() == 0) {
            c.face_at = state.faces(id, 0);
            c.face_end = state.faces(id, 1);
        }
        while (true) {
            int taken = 0;
            if (lane() == 0) taken = Kokkos::atomic_fetch_add(&next(), 1);
            const int s = __shfl_sync(all_lanes, taken, 0);
            if (s >= count) break;
            const int i = state.active(s);
            if (state.done(i) != to_finish) continue;
            int planes = 0;
            std::uint64_t live = 0;
            double radius2 = 0;
            load(c, state, i, planes, live, radius2);
            warp::finish<with_rings>(c, grid, out, begin + i, planes, live, radius2, state.status(i), state.work(i, 0),
                                     state.work(i, 1), state.work(i, 2));
            if (lane() == 0) state.done(i) = finished;
        }
        if (lane() == 0) {
            state.faces(id, 0) = c.face_at;
            state.faces(id, 1) = c.face_end;
        }
#else
        (void)member;
#endif
    }
};

// Mean, median, p99 and max of one column of per-cell counts, printed. Used by: construct (Plan::stats).
inline void print_counts(const char* name, std::vector<int> v) {
    if (v.empty()) return;
    double sum = 0;
    for (int x : v) sum += x;
    std::sort(v.begin(), v.end());
    const auto at = [&](double q) { return v[static_cast<std::size_t>(q * (v.size() - 1))]; };
    std::printf("rounds: %-8s mean=%.3f p50=%d p99=%d max=%d\n", name, sum / v.size(), at(0.5), at(0.99), v.back());
}

// Build every cell in rounds (see Plan), chunk after chunk; the cells the rounds leave go to the thread kernel.
// Used by: construct_warp.
template <class MemorySpace>
void construct(const Kokkos::Cuda& exec, const Grid<MemorySpace>& grid, Cells<MemorySpace>& out, const Plan& plan) {
    const bool rings = out.with_rings(), cube = grid.cube();
    const double half_width = detail::start_half_width(grid.box);
    const double unit = std::ldexp(1.0, -std::ilogb(grid.narrowest)), unit2 = unit * unit;
    const Stencil<MemorySpace> stencil = make_stencil(exec);
    const int chunk = Kokkos::min(grid.n, plan.chunk);
    const int sms = exec.cuda_device_prop().multiProcessorCount;
    const int most_blocks = 2 * min_blocks_per_sm * sms;
    Kokkos::Timer timer;
    double times[5] = {};  // other, gather, clip, finish, thread kernel (Plan::stats only: fenced)
    auto lap = [&](int k) {
        if (!plan.stats) return;
        exec.fence();
        times[k] += timer.seconds() * 1e3;
        timer.reset();
    };
    // Kept between calls: allocating 4 GB costs more than a build.
    static std::vector<std::pair<std::pair<int, int>, State<MemorySpace>>> kept;
    if (kept.empty() || kept[0].first != std::make_pair(chunk, plan.capacity)) {
        if (kept.empty()) Kokkos::push_finalize_hook([] { kept.clear(); });
        kept.clear();
        kept.push_back(
            {{chunk, plan.capacity}, State<MemorySpace>(chunk, plan.capacity, most_blocks * cells_per_block)});
    }
    State<MemorySpace>& state = kept[0].second;
    lap(0);
    Kokkos::View<int, MemorySpace> next("rounds_next");
    int off_base = 0;
    {
        const auto level = grid.level;
        const int base = grid.levels;
        Kokkos::parallel_reduce(
            "shell_voronoi::rounds::off_base_levels", Kokkos::RangePolicy<Kokkos::Cuda>(exec, 0, grid.n),
            KOKKOS_LAMBDA(int t, int& c) { c += level(t) != base; }, off_base);
    }
    std::vector<int> stats[4];
    auto gather = [&](int begin, int count, bool first_round) {
        const int blocks = Kokkos::min((count + gather_cells_per_block - 1) / gather_cells_per_block, most_blocks);
        Kokkos::TeamPolicy<Kokkos::Cuda,
                           Kokkos::LaunchBounds<gather_cells_per_block * warp::lanes, gather_blocks_per_sm>>
            policy(exec, blocks, gather_cells_per_block, warp::lanes);
        policy.set_scratch_size(0, Kokkos::PerTeam(gather_cells_per_block * sizeof(Balls)));
        auto run = [&](auto kernel) {
            kernel.grid = grid;
            kernel.state = state;
            kernel.stencil = stencil;
            kernel.next = next;
            kernel.begin = begin;
            kernel.count = count;
            kernel.plan = plan;
            kernel.first_round = first_round;
            kernel.half_width = half_width;
            Kokkos::parallel_for("shell_voronoi::rounds::gather", policy, kernel);
        };
        Kokkos::deep_copy(exec, next, 0);
        if (off_base > 0 && cube)
            run(Gather<MemorySpace, true, true>{});
        else if (off_base > 0)
            run(Gather<MemorySpace, true, false>{});
        else if (cube)
            run(Gather<MemorySpace, false, true>{});
        else
            run(Gather<MemorySpace, false, false>{});
    };
    auto clip = [&](int begin, int count, bool first_round) {
        const int blocks = Kokkos::min((count + cells_per_block - 1) / cells_per_block, most_blocks);
        Kokkos::TeamPolicy<Kokkos::Cuda, Kokkos::LaunchBounds<cells_per_block * warp::lanes, min_blocks_per_sm>> policy(
            exec, blocks, cells_per_block, warp::lanes);
        policy.set_scratch_size(0, Kokkos::PerTeam(cells_per_block * sizeof(warp::Polyhedron)));
        auto run = [&](auto kernel) {
            kernel.grid = grid;
            kernel.out = out;
            kernel.state = state;
            kernel.stencil = stencil;
            kernel.next = next;
            kernel.begin = begin;
            kernel.count = count;
            kernel.first_round = first_round;
            kernel.block = plan.block && plan.first == 27;
            kernel.half_width = half_width;
            kernel.unit = unit;
            kernel.unit2 = unit2;
            Kokkos::parallel_for("shell_voronoi::rounds::clip", policy, kernel);
        };
        Kokkos::deep_copy(exec, next, 0);
        if (rings && plan.apart)
            run(Clip<MemorySpace, true, false>{});
        else if (rings)
            run(Clip<MemorySpace, true, true>{});
        else if (plan.apart)
            run(Clip<MemorySpace, false, false>{});
        else
            run(Clip<MemorySpace, false, true>{});
    };
    auto finish = [&](int begin, int count) {
        const int blocks = Kokkos::min((count + cells_per_block - 1) / cells_per_block, most_blocks);
        Kokkos::TeamPolicy<Kokkos::Cuda, Kokkos::LaunchBounds<cells_per_block * warp::lanes, min_blocks_per_sm>> policy(
            exec, blocks, cells_per_block, warp::lanes);
        policy.set_scratch_size(0, Kokkos::PerTeam(cells_per_block * sizeof(warp::Polyhedron)));
        Kokkos::deep_copy(exec, next, 0);
        if (rings)
            Kokkos::parallel_for("shell_voronoi::rounds::finish", policy,
                                 Finish<MemorySpace, true>{grid, out, state, next, begin, count});
        else
            Kokkos::parallel_for("shell_voronoi::rounds::finish", policy,
                                 Finish<MemorySpace, false>{grid, out, state, next, begin, count});
    };
    detail::until_pool_fits(exec, out, [&] {
        Kokkos::deep_copy(exec, state.faces, 0);
        for (auto& s : stats) s.clear();
        for (int begin = 0; begin < grid.n; begin += chunk) {
            int count = Kokkos::min(chunk, grid.n - begin);
            const auto active = state.active;
            Kokkos::parallel_for(
                "shell_voronoi::rounds::all", Kokkos::RangePolicy<Kokkos::Cuda>(exec, 0, count),
                KOKKOS_LAMBDA(int i) { active(i) = i; });
            Kokkos::deep_copy(exec, state.work, 0);
            for (int round = 0; count > 0; ++round) {
                gather(begin, count, round == 0);
                lap(1);
                clip(begin, count, round == 0);
                lap(2);
                if (plan.apart) finish(begin, count);
                lap(3);
                const auto from = state.active, to = state.next_active;
                const auto done = state.done;
                int left = 0;
                Kokkos::parallel_scan(
                    "shell_voronoi::rounds::compact", Kokkos::RangePolicy<Kokkos::Cuda>(exec, 0, count),
                    KOKKOS_LAMBDA(int s, int& at, bool final) {
                        const int i = from(s);
                        if (done(i) == finished) return;
                        if (final) to(at) = i;
                        ++at;
                    },
                    left);
                std::swap(state.active, state.next_active);
                count = left;
            }
            if (plan.stats) {
                const auto work = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, state.work);
                const int cells = Kokkos::min(chunk, grid.n - begin);
                for (int k = 0; k < 4; ++k)
                    for (int i = 0; i < cells; ++i) stats[k].push_back(work(i, k));
            }
        }
        lap(0);
        if (plan.stats) {
            const auto status = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out.status);
            int by[status_count] = {};
            for (int t = 0; t < grid.n; ++t) ++by[status(t)];
            std::printf("rounds: to the thread kernel uncertified=%d plane=%d vertex=%d face=%d degenerate=%d\n",
                        by[uncertified], by[plane_overflow], by[vertex_overflow], by[face_overflow], by[degenerate]);
            lap(0);
        }
        detail::construct_cells<detail::RoundedCell>(exec, grid, stencil, out, detail::Pass::failed);
        lap(4);
    });
    if (plan.stats) {
        std::printf("rounds: ms other=%.2f gather=%.2f clip=%.2f finish=%.2f thread=%.2f\n", times[0], times[1],
                    times[2], times[3], times[4]);
        const auto status = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out.status);
        int bad = 0;
        for (int t = 0; t < grid.n; ++t) bad += status(t) != ok;
        std::printf("rounds: cells not ok after the thread kernel=%d\n", bad);
        const char* names[4] = {"reads", "clips", "cuts", "rounds"};
        for (int k = 0; k < 4; ++k) print_counts(names[k], stats[k]);
    }
}

// The plan from VORONOI_CLIP (main, split or rounds) and VORONOI_CLIP_TAKE / _CAPACITY / _FIRST / _CHUNK / _STATS;
// false for main. Prototype switch.
inline bool plan_from_environment(Plan& plan) {
    const char* mode = std::getenv("VORONOI_CLIP");
    if (mode == nullptr || std::string(mode) == "main") return false;
    auto number = [](const char* name, int fallback) {
        const char* v = std::getenv(name);
        return v ? std::atoi(v) : fallback;
    };
    if (std::string(mode) == "rounds") plan.take = 32;
    plan.take = number("VORONOI_CLIP_TAKE", plan.take);
    plan.capacity = number("VORONOI_CLIP_CAPACITY", plan.capacity);
    plan.first = number("VORONOI_CLIP_FIRST", plan.first);
    plan.chunk = number("VORONOI_CLIP_CHUNK", plan.chunk);
    plan.stats = number("VORONOI_CLIP_STATS", 0) != 0;
    plan.apart = number("VORONOI_CLIP_APART", 1) != 0;
    plan.block = number("VORONOI_CLIP_BLOCK", 1) != 0;
    plan.balls = number("VORONOI_CLIP_BALLS", plan.balls);
    return true;
}
#endif  // KOKKOS_ENABLE_CUDA

}  // namespace rounds

// Build every cell with one warp per cell, then rebuild the ones that overflowed with the per-thread kernel;
// with face rings if `out` records them. Other backends use that kernel throughout.
// Used by: Mesh<3>::rebuild.
template <class ExecSpace>
void construct_warp(const ExecSpace& exec, const Grid<typename ExecSpace::memory_space>& grid,
                    Cells<typename ExecSpace::memory_space>& out) {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        if (grid.n <= 0 || out.status.extent(0) != static_cast<std::size_t>(grid.n))
            throw std::invalid_argument("shell_voronoi::construct_warp: invalid grid or output size");
        rounds::Plan plan;
        if (rounds::plan_from_environment(plan)) {
            rounds::construct(exec, grid, out, plan);
            return;
        }
        const bool rings = out.with_rings(), cube = grid.cube();
        const double half_width = detail::start_half_width(grid.box);
        const double unit = std::ldexp(1.0, -std::ilogb(grid.narrowest)), unit2 = unit * unit;
        using Memory = typename ExecSpace::memory_space;
        const Stencil<Memory> stencil = make_stencil(exec);
        Kokkos::View<int, Memory> next_cell("shell_warp_next_cell");
        const int blocks = Kokkos::min((grid.n + warp::cells_per_block - 1) / warp::cells_per_block,
                                       2 * warp::min_blocks_per_sm * exec.cuda_device_prop().multiProcessorCount);
        // A block holds cells_per_block warps; each warp is a team's vector range.
        Kokkos::TeamPolicy<Kokkos::Cuda,
                           Kokkos::LaunchBounds<warp::cells_per_block * warp::lanes, warp::min_blocks_per_sm>>
            policy(exec, blocks, warp::cells_per_block, warp::lanes);
        policy.set_scratch_size(0, Kokkos::PerTeam(warp::cells_per_block * sizeof(warp::Polyhedron)));
        // Near-uniform input (every particle at the base level) takes the kernel without level changes.
        int off_base = 0;
        const auto level = grid.level;
        const int base = grid.levels;
        Kokkos::parallel_reduce(
            "shell_voronoi::off_base_levels", Kokkos::RangePolicy<ExecSpace>(exec, 0, grid.n),
            KOKKOS_LAMBDA(int t, int& count) { count += level(t) != base; }, off_base);
        detail::until_pool_fits(exec, out, [&] {
            Kokkos::deep_copy(exec, next_cell, 0);
            if (rings)
                Kokkos::parallel_for(
                    "shell_voronoi::construct_warp_rings", policy,
                    warp::Kernel<Memory, true, true>{grid, out, half_width, stencil, next_cell, unit, unit2});
            else if (off_base > 0 && cube)
                Kokkos::parallel_for(
                    "shell_voronoi::construct_warp", policy,
                    warp::Kernel<Memory, true, false, true>{grid, out, half_width, stencil, next_cell, unit, unit2});
            else if (off_base > 0)
                Kokkos::parallel_for(
                    "shell_voronoi::construct_warp", policy,
                    warp::Kernel<Memory, true, false>{grid, out, half_width, stencil, next_cell, unit, unit2});
            else if (cube)
                Kokkos::parallel_for(
                    "shell_voronoi::construct_warp", policy,
                    warp::Kernel<Memory, false, false, true>{grid, out, half_width, stencil, next_cell, unit, unit2});
            else
                Kokkos::parallel_for(
                    "shell_voronoi::construct_warp", policy,
                    warp::Kernel<Memory, false, false>{grid, out, half_width, stencil, next_cell, unit, unit2});
            detail::construct_cells<detail::RoundedCell>(exec, grid, stencil, out, detail::Pass::failed);
        });
        return;
    }
#endif
    construct(exec, grid, out);
}

}  // namespace shell_voronoi
