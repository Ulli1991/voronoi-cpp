#pragma once

#include "domain_tree.hpp"
#include "sparse_exchange.hpp"
#include "voronoi_mesh.hpp"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// The mesh on many ranks (MPI): voronoi::DistributedMesh<Exec>, one voronoi::Mesh<3> per rank over the particles the
// rank owns and a layer of ghosts, exact for every owned cell. The method and its proof are in docs/distributed.md.
namespace voronoi {

// Options of DistributedMesh. Lengths are in mean spacings of the rank's own particles (the cube root of its brick's
// volume per particle), so they follow the local density.
struct DistributedOptions {
    double halo = 3.0;  // the first guess of the ghost layer; a rank whose cells reach further grows its own
    double skin =
        1.0;  // layer on top of what the cells need: how far particles may drift before ghosts are imported again
    double imbalance = 1.2;  // the domains are cut again when the fullest rank holds this many times the mean
    // MPI reads and writes device memory (CUDA- or ROCm-aware MPI). Off: buffers are staged through host memory, which
    // costs nothing where the mesh already lives in host memory.
    bool gpu_aware_mpi = false;
    Layout layout;                           // of each rank's mesh; its re-sorts are off (import renumbers instead)
    Fallback fallback = Fallback::cheapest;  // of each rank's mesh
    // Every update after the first imports anew, as if the ghosts no longer covered the owned cells (for tests of callers).
    bool always_import = false;
};

// What an update of DistributedMesh did.
struct DistributedReport {
    Report local;           // this rank's mesh
    bool imported = false;  // ghosts were imported anew and every rank's mesh was built from scratch
    bool redistributed =
        false;  // the particles this rank owns changed: DistributedMesh::redistribute moves the caller's rows
    bool decomposed = false;  // the domains were cut anew
    int rounds = 0;           // import rounds (more than one: some rank's ghost layer grew)
    double slack = 0;  // how far, in grid steps, the particles may still drift before the next import (this rank)
};

// Seconds spent by DistributedMesh::update since construction, by phase (this rank's wall clock, kernels fenced).
struct DistributedTimings {
    double ghosts = 0;  // ghost positions fetched each step (pack, MPI, unpack)
    double mesh = 0;    // the rank's Mesh::update
    double check = 0;   // the slack check and the reductions over the ranks
    double renew = 0;   // domains, migration, ghost import and builds from scratch
};

namespace distributed {

// Element (i, c) of a view of rank 1 (c = 0) or 2.
template <class V>
KOKKOS_INLINE_FUNCTION typename V::reference_type at(const V& v, int i, int c) {
    if constexpr (V::rank() == 1) {
        (void)c;
        return v(i);
    } else {
        return v(i, c);
    }
}
// The columns of such a view (1 for rank 1).
template <class V>
int columns(const V& v) {
    if constexpr (V::rank() == 1) {
        return 1;
    } else {
        return static_cast<int>(v.extent(1));
    }
}

// Whether grid point k(i) lies in the box [from, from + extent) taken periodically. Used by: the ghost selection.
template <class K>
struct Inside {
    K k;
    long long from[3], extent[3], period[3];
    KOKKOS_INLINE_FUNCTION bool operator()(int i) const {
        for (int a = 0; a < 3; ++a) {
            long long d = (k(i, a) - from[a]) % period[a];
            if (d < 0) d += period[a];
            if (d >= extent[a]) return false;
        }
        return true;
    }
};

}  // namespace distributed

// The 3D Voronoi mesh of particles spread over the ranks of an MPI communicator, in a periodic box.
//
// Every rank owns the particles in its brick of the box (domain_tree.hpp) and builds a voronoi::Mesh<3> of them and of
// a layer of ghosts around the brick (copies of other ranks' particles), closed into a periodic box of its own on the
// global integer grid, so every exact test is the one a single mesh of all particles would make. Cells of owned
// particles are exactly the cells of that single mesh; ghost cells are not, and are there only as neighbours.
//
// Local numbering: particles 0 .. owned() - 1 are owned, owned() .. size() - 1 ghosts; mesh() names them so.
//
//   update(x)        every step, collective. x(i, a), i < owned(): the new positions of this rank's particles in the
//                    global box. Ghost positions are fetched and the rank's mesh is repaired (Mesh::update). When some
//                    owned cell anywhere is no longer covered by its rank's ghosts, every rank moves the particles that
//                    left its brick to their new ranks, imports ghosts anew and builds from scratch.
//   redistribute(v)  after an update that reports `redistributed`: the rows of v follow their particles, across ranks.
//   exchange(v)      v(i, ..) of the ghosts, i >= owned(), filled from the ranks that own them.
//   accumulate(v)    the reverse: ghost rows are added to the rows of their owners.
//
// Used by: callers with MPI (luna-cpp); tests in src/test/distributed_test.cpp.
template <class ExecSpace = Kokkos::DefaultExecutionSpace>
class DistributedMesh {
public:
    using Memory = typename ExecSpace::memory_space;
    using i64 = exact_predicates::i64;
    using LocalMesh = Mesh<3, ExecSpace>;
    template <class T>
    using View = Kokkos::View<T, Memory>;
    using Steps = Kokkos::View<int* [3], Kokkos::LayoutRight, Memory>;
    using Positions = Kokkos::View<double* [3], Kokkos::LayoutRight, Memory>;

    DistributedMesh(MPI_Comm comm, const ExecSpace& exec, const ep::Box& box, const DistributedOptions& options = {})
        : exec_(exec), box_(detail::usable(box, false)), options_(options) {
        MPI_Comm_dup(comm, &comm_);
        MPI_Comm_rank(comm_, &rank_);
        MPI_Comm_size(comm_, &ranks_);
        options_.layout.every = 0;  // the ranks' meshes keep the numbering given at import
        options_.layout.flips = 0;
        options_.layout.far = 0;
        options_.layout.at_build = false;
    }
    DistributedMesh(const DistributedMesh&) = delete;
    DistributedMesh& operator=(const DistributedMesh&) = delete;
    ~DistributedMesh() {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) MPI_Comm_free(&comm_);
    }

    // See the class comment. The first call takes whatever particles the rank holds (any split of all particles over
    // the ranks), cuts the domains and reports `redistributed`. Throws std::runtime_error, on every rank alike, when
    // some rank's mesh cannot be built (what Mesh<3> refuses: particles on one grid position, too few particles).
    template <class X>
    DistributedReport update(const X& x) {
        const int n = static_cast<int>(x.extent(0));
        DistributedReport report;
        if (!built_) {
            owned_ = n;
            ghosts_ = 0;
            steps_ = Steps(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_steps")), n);
            Kokkos::Timer timer;
            snap(x);
            renew(report);
            lap(timer, &DistributedTimings::renew);
            return report;
        }
        if (n != owned_) throw std::invalid_argument("voronoi::DistributedMesh::update: x must have owned() rows");
        // How far any particle moved, per axis, in grid steps: particles this rank has not imported may have come
        // that much closer.
        Kokkos::Timer timer;
        const long long moved = snap(x);
        long long most = 0;
        MPI_Allreduce(&moved, &most, 1, MPI_LONG_LONG, MPI_MAX, comm_);
        drift_ += most;
        lap(timer, &DistributedTimings::check);
        forward(steps_, steps_, owned_, tag_rows);
        lap(timer, &DistributedTimings::ghosts);
        int stale = 0;
        if (size() > 0) {
            place();
            try {
                report.local = mesh_->update(local_);
                lap(timer, &DistributedTimings::mesh);
                report.slack = slack() - static_cast<double>(drift_);
                stale = report.slack < 0;
            } catch (const std::runtime_error&) {
                stale = 1;
            }
        }
        if (options_.always_import) stale = 1;
        int any = 0;
        MPI_Allreduce(&stale, &any, 1, MPI_INT, MPI_LOR, comm_);
        lap(timer, &DistributedTimings::check);
        if (any) {
            renew(report);
            lap(timer, &DistributedTimings::renew);
        }
        return report;
    }

    // After an update that reported `redistributed`: v, one row per particle the rank owned before that update, becomes
    // one row per particle it owns now (owned() rows, v is reallocated); rows travel between ranks with their particles.
    // Collective. Positions are the caller's rows like any other.
    template <class V>
    void redistribute(V& v) const {
        using Value = typename V::non_const_value_type;
        if (static_cast<int>(v.extent(0)) != plan_.before)
            throw std::invalid_argument(
                "voronoi::DistributedMesh::redistribute: v must have the rows of before the update");
        const int cols = distributed::columns(v);
        const int leaving = plan_.send_offset.back(), arriving = plan_.recv_offset.back();
        const int kept = static_cast<int>(plan_.keep.extent(0));
        Buffer<Value> out("distributed_out", leaving, cols), staged("distributed_staged", kept + arriving, cols);
        const auto keep = plan_.keep, send = plan_.send_index;
        Kokkos::parallel_for(
            "distributed::leaving", Kokkos::RangePolicy<ExecSpace>(exec_, 0, leaving), KOKKOS_LAMBDA(int j) {
                for (int c = 0; c < cols; ++c) out(j, c) = distributed::at(v, send(j), c);
            });
        Kokkos::parallel_for(
            "distributed::kept", Kokkos::RangePolicy<ExecSpace>(exec_, 0, kept), KOKKOS_LAMBDA(int j) {
                for (int c = 0; c < cols; ++c) staged(j, c) = distributed::at(v, keep(j), c);
            });
        Buffer<Value> in(Kokkos::subview(staged, std::make_pair(kept, kept + arriving), Kokkos::ALL));
        transfer(out, plan_.send_rank, plan_.send_offset, in, plan_.recv_rank, plan_.recv_offset, tag_migrate);
        V moved = resized(v, plan_.after);
        const auto order = plan_.order;
        Kokkos::parallel_for(
            "distributed::arrived", Kokkos::RangePolicy<ExecSpace>(exec_, 0, plan_.after), KOKKOS_LAMBDA(int i) {
                for (int c = 0; c < cols; ++c) distributed::at(moved, i, c) = staged(order(i), c);
            });
        exec_.fence();
        v = moved;
    }

    // The ghost rows of v (size() rows or more), owned() .. size() - 1, from the ranks that own those particles.
    // Collective.
    template <class V>
    void exchange(const V& v) const {
        if (static_cast<int>(v.extent(0)) < size())
            throw std::invalid_argument("voronoi::DistributedMesh::exchange: v must have size() rows");
        forward(v, v, owned_, tag_rows);
    }

    // The reverse of exchange: each ghost row of v is added to the row of the particle on the rank that owns it, block
    // by block in rank order (the same sum every run); the ghost rows are left as they are. Collective.
    template <class V>
    void accumulate(const V& v) const {
        using Value = typename V::non_const_value_type;
        if (static_cast<int>(v.extent(0)) < size())
            throw std::invalid_argument("voronoi::DistributedMesh::accumulate: v must have size() rows");
        const int cols = distributed::columns(v), first = owned_;
        Buffer<Value> out("distributed_out", ghosts_, cols), in("distributed_in", send_offset_.back(), cols);
        Kokkos::parallel_for(
            "distributed::ghost_rows", Kokkos::RangePolicy<ExecSpace>(exec_, 0, ghosts_), KOKKOS_LAMBDA(int j) {
                for (int c = 0; c < cols; ++c) out(j, c) = distributed::at(v, first + j, c);
            });
        transfer(out, recv_rank_, recv_offset_, in, send_rank_, send_offset_, tag_rows);
        const auto index = send_index_;
        for (std::size_t b = 0; b + 1 < send_offset_.size(); ++b)  // a particle is listed once per block
            Kokkos::parallel_for(
                "distributed::accumulate", Kokkos::RangePolicy<ExecSpace>(exec_, send_offset_[b], send_offset_[b + 1]),
                KOKKOS_LAMBDA(int j) {
                    for (int c = 0; c < cols; ++c) distributed::at(v, index(j), c) += in(j, c);
                });
        exec_.fence();
    }

    int owned() const { return owned_; }
    int ghosts() const { return ghosts_; }
    int size() const { return owned_ + ghosts_; }
    // This rank's mesh: Mesh<3> over size() particles, in the rank's own periodic box. Faces with an owned cell on
    // either side are exact; area vectors and centroids (relative to the owner) need no shift, positions() do (origin).
    // Throws std::logic_error on a rank without particles.
    LocalMesh& mesh() {
        if (!mesh_) throw std::logic_error("voronoi::DistributedMesh::mesh: this rank has no particles");
        return *mesh_;
    }
    const LocalMesh& mesh() const {
        if (!mesh_) throw std::logic_error("voronoi::DistributedMesh::mesh: this rank has no particles");
        return *mesh_;
    }
    bool has_mesh() const { return static_cast<bool>(mesh_); }
    // mesh().positions() + origin(a), wrapped into the global box, is a particle's snapped position there.
    double origin(int a) const { return static_cast<double>(from_[a]) * box_.step; }
    // The particles on the global grid, size() rows: steps of sides().step along each axis, in [0, sides().period).
    Kokkos::View<const int* [3], Kokkos::LayoutRight, Memory> grid_steps() const { return steps_; }
    const ep::Box& sides() const { return box_; }
    // This rank's brick, [lo, hi) in grid steps of the global box, and the ranks' tree.
    const distributed::Tree<Memory>& domains() const { return tree_; }
    MPI_Comm communicator() const { return comm_; }
    int rank() const { return rank_; }
    // The ranks ghosts come from, and the first ghost of each (ghost j is particle owned() + j); one more entry ends
    // the last block.
    const std::vector<int>& ghost_ranks() const { return recv_rank_; }
    const std::vector<int>& ghost_offsets() const { return recv_offset_; }
    // The ghost layer in use, in grid steps of the global box.
    double halo() const { return halo_; }
    const DistributedTimings& timings() const { return timings_; }

private:
    template <class Value>
    using Buffer = Kokkos::View<Value**, Kokkos::LayoutRight, Memory>;
    static constexpr int tag_request = 7101, tag_reply = 7102, tag_rows = 7103, tag_migrate = 7104;
    static constexpr bool host_memory = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Memory>::accessible;

    // Adds the time since `timer` started to the phase `field` and restarts the timer.
    void lap(Kokkos::Timer& timer, double DistributedTimings::*field) {
        exec_.fence();
        timings_.*field += timer.seconds();
        timer.reset();
    }

    // A view like v with n rows (contents undefined).
    template <class V>
    static V resized(const V& v, int n) {
        if constexpr (V::rank() == 1) {
            return V(Kokkos::view_alloc(Kokkos::WithoutInitializing, v.label()), n);
        } else {
            return V(Kokkos::view_alloc(Kokkos::WithoutInitializing, v.label()), n, v.extent(1));
        }
    }

    // steps_(i) = the grid steps of x(i), i < owned_; returns the largest change of a coordinate (0 before a mesh).
    template <class X>
    long long snap(const X& x) {
        const auto steps = steps_;
        const ep::Box box = box_;
        const bool compare = built_;
        long long moved = 0;
        Kokkos::parallel_reduce(
            "distributed::snap", Kokkos::RangePolicy<ExecSpace>(exec_, 0, owned_),
            KOKKOS_LAMBDA(int i, long long& most) {
                for (int a = 0; a < 3; ++a) {
                    const int k = ep::snap(x(i, a), box, a);
                    if (compare) {
                        const long long d = ep::delta(steps(i, a), k, box.period[a]);
                        most = Kokkos::max(most, d < 0 ? -d : d);
                    }
                    steps(i, a) = k;
                }
            },
            Kokkos::Max<long long>(moved));
        return moved;
    }

    // local_ = the positions of all size() particles in the rank's box: steps from the box's corner, wrapped into it
    // (a ghost that left the layer lands somewhere inside; the slack check distrusts everything near it).
    void place() {
        const int n = size();
        if (static_cast<int>(local_.extent(0)) != n)
            local_ =
                Positions(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_positions")), n);
        const auto steps = steps_;
        const auto local = local_;
        const ep::Box box = box_;
        const long long from[3] = {from_[0], from_[1], from_[2]}, extent[3] = {extent_[0], extent_[1], extent_[2]};
        Kokkos::parallel_for(
            "distributed::place", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n), KOKKOS_LAMBDA(int i) {
                for (int a = 0; a < 3; ++a) {
                    long long d = (steps(i, a) - from[a]) % box.period[a];
                    if (d < 0) d += box.period[a];
                    if (d >= extent[a]) {  // it left the box: through the nearer face, and in again at the opposite one
                        const long long above = d - extent[a], below = box.period[a] - d;
                        d = above <= below ? above % extent[a] : extent[a] - 1 - (below - 1) % extent[a];
                    }
                    local(i, a) = static_cast<double>(d) * box.step;
                }
            });
    }

    // How far (grid steps) the circumsphere of any tetrahedron with an owned corner stays from the faces of the rank's
    // box that are not the global box's: such a tetrahedron is one of the global mesh while its sphere holds only
    // places from which this rank imported every particle (docs/distributed.md). Negative: some sphere leaves the box.
    double slack() const {
        if (full_[0] && full_[1] && full_[2]) return 1e300;
        const auto& tets = mesh_->tetrahedra();
        const auto& state = mesh_->repair_state();
        const auto vertex = tets.vertex;
        const auto centre = tets.centre;
        const auto alive = state.alive;
        const auto point = state.point;
        const int owned = owned_;
        const double extent[3] = {static_cast<double>(extent_[0]), static_cast<double>(extent_[1]),
                                  static_cast<double>(extent_[2])};
        const bool full[3] = {full_[0], full_[1], full_[2]};
        double least = 1e300;
        Kokkos::parallel_reduce(
            "distributed::slack", Kokkos::RangePolicy<ExecSpace>(exec_, 0, state.count),
            KOKKOS_LAMBDA(int t, double& low) {
                if (!alive(t)) return;
                const int v0 = vertex(t, 0);
                if (v0 >= owned && vertex(t, 1) >= owned && vertex(t, 2) >= owned && vertex(t, 3) >= owned) return;
                double r2 = 0;
                for (int a = 0; a < 3; ++a) {
                    double d = centre(t, a) - point(v0, a);
                    d = d > 0.5 * extent[a] ? d - extent[a] : d < -0.5 * extent[a] ? d + extent[a] : d;
                    r2 += d * d;
                }
                const double r = Kokkos::sqrt(r2) + 2;  // rounding of the centre and of the root: under a step each
                for (int a = 0; a < 3; ++a)
                    if (!full[a]) low = Kokkos::min(low, Kokkos::min(centre(t, a) - r, extent[a] - centre(t, a) - r));
            },
            Kokkos::Min<double>(least));
        return least;
    }

    // Pointers MPI can read or write for a device buffer: the buffer itself (host memory, or GPU-aware MPI), else a
    // host copy that `land` copies back.
    template <class B>
    struct Staged {
        typename B::host_mirror_type host;
        char* data = nullptr;
    };
    template <class B>
    Staged<B> stage(const B& buffer, bool filled) const {
        Staged<B> s;
        exec_.fence();
        if (host_memory || options_.gpu_aware_mpi) {
            s.data = reinterpret_cast<char*>(buffer.data());
        } else {
            s.host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, buffer);
            if (filled) Kokkos::deep_copy(s.host, buffer);
            s.data = reinterpret_cast<char*>(s.host.data());
        }
        return s;
    }
    template <class B>
    void land(const Staged<B>& s, const B& buffer) const {
        if (!(host_memory || options_.gpu_aware_mpi)) Kokkos::deep_copy(buffer, s.host);
    }

    // Rows [send_offset[b], send_offset[b + 1]) of `out` go to send_rank[b]; rows of `in` arrive likewise. Both sides
    // know their partners.
    template <class B>
    void transfer(const B& out, const std::vector<int>& send_rank, const std::vector<int>& send_offset, const B& in,
                  const std::vector<int>& recv_rank, const std::vector<int>& recv_offset, int tag) const {
        const std::size_t row = out.extent(1) * sizeof(typename B::value_type);
        const auto from = stage(out, true), to = stage(in, false);
        std::vector<MPI_Request> requests;
        requests.reserve(send_rank.size() + recv_rank.size());
        auto bytes = [&](const std::vector<int>& offset, std::size_t b) {
            const std::size_t count = static_cast<std::size_t>(offset[b + 1] - offset[b]) * row;
            if (count > static_cast<std::size_t>(INT_MAX))
                throw std::length_error("voronoi::DistributedMesh: a message of more than 2^31 bytes");
            return static_cast<int>(count);
        };
        for (std::size_t b = 0; b < recv_rank.size(); ++b) {
            requests.emplace_back();
            MPI_Irecv(to.data + recv_offset[b] * row, bytes(recv_offset, b), MPI_BYTE, recv_rank[b], tag, comm_,
                      &requests.back());
        }
        for (std::size_t b = 0; b < send_rank.size(); ++b) {
            requests.emplace_back();
            MPI_Isend(from.data + send_offset[b] * row, bytes(send_offset, b), MPI_BYTE, send_rank[b], tag, comm_,
                      &requests.back());
        }
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
        land(to, in);
    }

    // Owned rows of `source` to the ghost rows of `target` (from row `first`) on the ranks that import them.
    template <class Source, class Target>
    void forward(const Source& source, const Target& target, int first, int tag) const {
        using Value = typename Target::non_const_value_type;
        const int cols = distributed::columns(target), sent = send_offset_.back(), ghosts = ghosts_;
        Buffer<Value> out("distributed_out", sent, cols), in("distributed_in", ghosts, cols);
        const auto index = send_index_;
        Kokkos::parallel_for(
            "distributed::pack", Kokkos::RangePolicy<ExecSpace>(exec_, 0, sent), KOKKOS_LAMBDA(int j) {
                for (int c = 0; c < cols; ++c) out(j, c) = distributed::at(source, index(j), c);
            });
        transfer(out, send_rank_, send_offset_, in, recv_rank_, recv_offset_, tag);
        Kokkos::parallel_for(
            "distributed::unpack", Kokkos::RangePolicy<ExecSpace>(exec_, 0, ghosts), KOKKOS_LAMBDA(int j) {
                for (int c = 0; c < cols; ++c) distributed::at(target, first + j, c) = in(j, c);
            });
        exec_.fence();
    }

    // The mean spacing of this rank's particles in grid steps: the cube root of its brick's volume per particle.
    double spacing() const {
        double volume = 1;
        for (int a = 0; a < 3; ++a) volume *= static_cast<double>(tree_.hi[rank_][a] - tree_.lo[rank_][a]);
        return std::cbrt(volume / std::max(owned_, 1));
    }

    // Everything anew: domains if they are out of balance, particles to the ranks of their bricks, ghosts, meshes.
    void renew(DistributedReport& report) {
        report.imported = true;
        long long counts[2] = {owned_, owned_}, all[2];
        MPI_Allreduce(&counts[0], &all[0], 1, MPI_LONG_LONG, MPI_SUM, comm_);
        MPI_Allreduce(&counts[1], &all[1], 1, MPI_LONG_LONG, MPI_MAX, comm_);
        if (all[0] == 0) throw std::invalid_argument("voronoi::DistributedMesh: no particles");
        if (!built_ || static_cast<double>(all[1]) * ranks_ > options_.imbalance * static_cast<double>(all[0])) {
            tree_ = distributed::bisect(comm_, exec_, steps_, owned_, box_.period);
            report.decomposed = true;
        }
        report.redistributed = migrate(!built_);
        exports_.clear();
        drift_ = 0;
        const double unit = spacing();
        halo_ = need_ > 0 ? need_ + options_.skin * unit : (options_.halo + options_.skin) * unit;
        int again = 1, failed_before = 0;
        std::string why;
        for (report.rounds = 1; report.rounds <= 24; ++report.rounds) {
            import(again != 0);
            int grow = 0, failed = 0;
            if (again && size() > 0) {
                place();
                mesh_ = std::make_unique<LocalMesh>(exec_, local_box_);
                mesh_->set_layout(options_.layout);
                mesh_->set_fallback(options_.fallback);
                const bool whole = full_[0] && full_[1] && full_[2];
                try {
                    report.local = mesh_->rebuild(local_);
                    report.slack = slack();
                    // Half the skin left is enough to go on; less, and the layer grows by what is missing.
                    if (report.slack < 0.5 * options_.skin * unit) {
                        grow = 1;
                        // A sphere that wraps around the rank's box says little about how much is missing: at most double.
                        halo_ = std::min(1.05 * (halo_ + options_.skin * unit - report.slack), 2 * halo_ + unit);
                    } else if (!whole) {
                        need_ = std::max(halo_ - report.slack, unit);
                    }
                } catch (const std::runtime_error& error) {  // refused: cells reach past the layer, or the input is bad
                    why = error.what();
                    mesh_.reset();
                    grow = 1;
                    failed = whole;  // nothing left to grow
                    halo_ = 1.5 * halo_ + unit;
                }
            } else if (again) {
                mesh_.reset();
            }
            again = grow;
            int flags[2] = {grow, failed}, any[2];
            MPI_Allreduce(flags, any, 2, MPI_INT, MPI_LOR, comm_);
            failed_before = any[1];
            if (!any[0] || any[1]) break;
        }
        int unfinished = again, any = 0;
        MPI_Allreduce(&unfinished, &any, 1, MPI_INT, MPI_LOR, comm_);
        if (any || failed_before) {
            built_ = false;
            mesh_.reset();
            throw std::runtime_error(why.empty()
                                         ? "voronoi::DistributedMesh: another rank's mesh could not be built"
                                         : "voronoi::DistributedMesh: rank " + std::to_string(rank_) + ": " + why);
        }
        built_ = true;
    }

    // Every particle to the rank whose brick holds it; the rows are then put along a Hilbert curve. Fills plan_ for
    // redistribute. Returns whether this rank's rows changed (always with `sort`).
    bool migrate(bool sort) {
        const int n = owned_, me = rank_;
        View<int*> target(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_target")), n);
        const auto steps = steps_;
        const auto nodes = tree_.nodes;
        const bool single = ranks_ == 1;
        int leaving = 0;
        Kokkos::parallel_reduce(
            "distributed::target", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n),
            KOKKOS_LAMBDA(int i, int& away) {
                const int k[3] = {steps(i, 0), steps(i, 1), steps(i, 2)};
                target(i) = distributed::owner(nodes, single, k);
                away += target(i) != me;
            },
            leaving);
        long long local = leaving, moving = 0;
        MPI_Allreduce(&local, &moving, 1, MPI_LONG_LONG, MPI_SUM, comm_);
        plan_ = Plan{};
        plan_.before = n;
        if (moving == 0 && !sort) {  // nothing moves anywhere: the rows stay as they are
            plan_.after = n;
            plan_.send_offset = plan_.recv_offset = {0};
            return false;
        }
        // Who goes where: the rows that stay in order, the rows that leave grouped by rank.
        const auto target_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, target);
        std::vector<int> keep;
        std::map<int, std::vector<int>> away;
        keep.reserve(n - leaving);
        for (int i = 0; i < n; ++i) {
            if (target_host(i) == me)
                keep.push_back(i);
            else
                away[target_host(i)].push_back(i);
        }
        std::vector<int> send;
        send.reserve(leaving);
        plan_.send_offset = {0};
        for (const auto& [rank, rows] : away) {
            plan_.send_rank.push_back(rank);
            send.insert(send.end(), rows.begin(), rows.end());
            plan_.send_offset.push_back(static_cast<int>(send.size()));
        }
        plan_.keep = to_device(keep, "distributed_keep");
        plan_.send_index = to_device(send, "distributed_leave");
        // The grid steps travel now, by messages whose receivers do not know of them yet; the caller's rows later.
        const auto steps_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, steps_);
        std::vector<distributed::Message> out(plan_.send_rank.size());
        for (std::size_t b = 0; b < out.size(); ++b) {
            out[b].rank = plan_.send_rank[b];
            out[b].bytes.resize(3 * sizeof(int) * (plan_.send_offset[b + 1] - plan_.send_offset[b]));
            int* row = reinterpret_cast<int*>(out[b].bytes.data());
            for (int j = plan_.send_offset[b]; j < plan_.send_offset[b + 1]; ++j, row += 3)
                for (int a = 0; a < 3; ++a) row[a] = steps_host(send[j], a);
        }
        const auto in = distributed::sparse_exchange(comm_, out, tag_migrate);
        plan_.recv_offset = {0};
        for (const auto& message : in) {
            plan_.recv_rank.push_back(message.rank);
            plan_.recv_offset.push_back(plan_.recv_offset.back() +
                                        static_cast<int>(message.bytes.size() / (3 * sizeof(int))));
        }
        const int kept = static_cast<int>(keep.size()), after = kept + plan_.recv_offset.back();
        Kokkos::View<int* [3], Kokkos::LayoutRight, Kokkos::HostSpace> staged_host(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_staged")), after);
        for (int j = 0; j < kept; ++j)
            for (int a = 0; a < 3; ++a) staged_host(j, a) = steps_host(keep[j], a);
        for (std::size_t b = 0; b < in.size(); ++b)
            if (!in[b].bytes.empty())
                std::memcpy(&staged_host(kept + plan_.recv_offset[b], 0), in[b].bytes.data(), in[b].bytes.size());
        Steps staged(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_steps")), after);
        Kokkos::deep_copy(staged, staged_host);
        plan_.after = after;
        plan_.order =
            View<int*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_order")), after);
        mesh_order::cell_order(exec_, staged, after, Curve::hilbert, plan_.order);
        steps_ = Steps(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_steps")), after);
        mesh_order::gather(exec_, plan_.order, staged, steps_);
        exec_.fence();
        owned_ = after;
        ghosts_ = 0;
        return true;
    }

    View<int*> to_device(const std::vector<int>& values, const char* label) const {
        View<int*> device(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), values.size());
        Kokkos::deep_copy(device, Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                      values.data(), values.size()));
        return device;
    }

    // One round of ghost import, collective. A rank that asks (`ask`) sets its box, the brick widened by halo_ on
    // every side (the whole axis where that reaches around the global box), tells the ranks whose bricks the box meets,
    // and takes their particles in it as its ghosts; every rank answers the requests it gets and remembers what it sent.
    void import(bool ask) {
        std::vector<distributed::Message> requests;
        std::set<int> sources;
        if (ask) {
            const i64 layer = static_cast<i64>(std::ceil(halo_));
            i64 extent[3];
            for (int a = 0; a < 3; ++a) {
                from_[a] = tree_.lo[rank_][a] - layer;
                extent[a] = tree_.hi[rank_][a] - tree_.lo[rank_][a] + 2 * layer;
                full_[a] = extent[a] >= box_.period[a];
                if (full_[a]) from_[a] = 0, extent[a] = box_.period[a];
                extent_[a] = extent[a];
            }
            local_box_ = box_.on_grid(extent);
            tree_.overlapping(from_, extent_, box_.period, sources);
            sources.erase(rank_);
            for (int source : sources) {
                distributed::Message m{source, std::vector<char>(6 * sizeof(i64))};
                std::memcpy(m.bytes.data(), from_, 3 * sizeof(i64));
                std::memcpy(m.bytes.data() + 3 * sizeof(i64), extent_, 3 * sizeof(i64));
                requests.push_back(std::move(m));
            }
        }
        const auto asked = distributed::sparse_exchange(comm_, requests, tag_request);
        // Answers: the grid steps of the owned particles in each asker's box.
        std::vector<Kokkos::View<int* [3], Kokkos::LayoutRight, Kokkos::HostSpace>> answers(asked.size());
        std::vector<MPI_Request> sends(asked.size(), MPI_REQUEST_NULL);
        for (std::size_t q = 0; q < asked.size(); ++q) {
            i64 box[6];
            std::memcpy(box, asked[q].bytes.data(), sizeof(box));
            distributed::Inside<Steps> inside{steps_,
                                              {box[0], box[1], box[2]},
                                              {box[3], box[4], box[5]},
                                              {box_.period[0], box_.period[1], box_.period[2]}};
            int count = 0;
            Kokkos::parallel_reduce(
                "distributed::count", Kokkos::RangePolicy<ExecSpace>(exec_, 0, owned_),
                KOKKOS_LAMBDA(int i, int& c) { c += inside(i); }, count);
            View<int*> list(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_export")), count);
            Kokkos::parallel_scan(
                "distributed::select", Kokkos::RangePolicy<ExecSpace>(exec_, 0, owned_),
                KOKKOS_LAMBDA(int i, int& at, bool final) {
                    if (!inside(i)) return;
                    if (final) list(at) = i;
                    ++at;
                });
            Steps rows(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_rows")), count);
            mesh_order::gather(exec_, list, steps_, rows);
            exec_.fence();
            exports_[asked[q].rank] = list;
            answers[q] = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, rows);
            if (static_cast<std::size_t>(count) * 3 * sizeof(int) > static_cast<std::size_t>(INT_MAX))
                throw std::length_error("voronoi::DistributedMesh: a ghost message of more than 2^31 bytes");
            MPI_Isend(answers[q].data(), count * 3 * static_cast<int>(sizeof(int)), MPI_BYTE, asked[q].rank, tag_reply,
                      comm_, &sends[q]);
        }
        if (ask) {
            std::vector<std::vector<int>> rows;
            recv_rank_.clear();
            recv_offset_ = {0};
            for (int source : sources) {
                MPI_Status status;
                MPI_Probe(source, tag_reply, comm_, &status);
                int bytes = 0;
                MPI_Get_count(&status, MPI_BYTE, &bytes);
                rows.emplace_back(bytes / sizeof(int));
                MPI_Recv(rows.back().data(), bytes, MPI_BYTE, source, tag_reply, comm_, MPI_STATUS_IGNORE);
                if (bytes == 0) {
                    rows.pop_back();
                    continue;
                }
                recv_rank_.push_back(source);
                recv_offset_.push_back(recv_offset_.back() + bytes / static_cast<int>(3 * sizeof(int)));
            }
            ghosts_ = recv_offset_.back();
            Kokkos::resize(steps_, owned_ + ghosts_);
            Kokkos::View<int* [3], Kokkos::LayoutRight, Kokkos::HostSpace> ghost_host(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("distributed_ghosts")), ghosts_);
            for (std::size_t b = 0; b < rows.size(); ++b)
                std::memcpy(&ghost_host(recv_offset_[b], 0), rows[b].data(), rows[b].size() * sizeof(int));
            if (ghosts_ > 0)
                Kokkos::deep_copy(Kokkos::subview(steps_, std::make_pair(owned_, owned_ + ghosts_), Kokkos::ALL),
                                  ghost_host);
        }
        MPI_Waitall(static_cast<int>(sends.size()), sends.data(), MPI_STATUSES_IGNORE);
        // What this rank sends from now on, block by block in rank order. An asker whose box holds none of this rank's
        // particles is dropped on both sides.
        std::vector<int> send;
        send_rank_.clear();
        send_offset_ = {0};
        for (auto it = exports_.begin(); it != exports_.end();) {
            if (it->second.extent(0) == 0) {
                it = exports_.erase(it);
                continue;
            }
            const auto list = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, it->second);
            send.insert(send.end(), list.data(), list.data() + list.extent(0));
            send_rank_.push_back(it->first);
            send_offset_.push_back(static_cast<int>(send.size()));
            ++it;
        }
        send_index_ = to_device(send, "distributed_send");
    }

    // How the rows of the last migration moved: rows keep(j) stay, rows send_index of each block leave for send_rank,
    // blocks arrive from recv_rank; row i afterwards is row order(i) of [kept, arrived].
    struct Plan {
        int before = 0, after = 0;
        View<int*> keep, send_index, order;
        std::vector<int> send_rank, send_offset{0}, recv_rank, recv_offset{0};
    };

    MPI_Comm comm_ = MPI_COMM_NULL;
    int rank_ = 0, ranks_ = 1;
    ExecSpace exec_;
    ep::Box box_, local_box_;
    DistributedOptions options_;
    distributed::Tree<Memory> tree_;
    bool built_ = false;
    int owned_ = 0, ghosts_ = 0;
    Steps steps_;                                      // grid steps in the global box of the size() particles
    Positions local_;                                  // their positions in the rank's box
    i64 from_[3] = {0, 0, 0}, extent_[3] = {0, 0, 0};  // the rank's box in the global grid
    bool full_[3] = {true, true, true};                // the axes on which it is the global box
    double halo_ = 0, need_ = 0;  // the ghost layer in use, and what the cells needed of it (steps)
    long long drift_ = 0;         // steps any particle may have moved since the import
    std::unique_ptr<LocalMesh> mesh_;
    std::map<int, View<int*>> exports_;  // per asking rank, the owned particles it imports
    std::vector<int> send_rank_, send_offset_{0}, recv_rank_, recv_offset_{0};
    View<int*> send_index_;
    Plan plan_;
    DistributedTimings timings_;
};

}  // namespace voronoi
