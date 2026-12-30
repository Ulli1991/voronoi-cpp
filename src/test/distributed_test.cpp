// voronoi::DistributedMeshN<D> (2D and 3D) against one voronoi::Mesh<D> of all particles, under mpirun with any number
// of ranks: every owned cell's faces, areas and volume, ghosts, migration; static inputs and steps of a flow
// (docs/distributed.md, "Tests").
#include "distributed_mesh.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace ep = exact_predicates;
using Exec = Kokkos::DefaultExecutionSpace;
template <int D>
using HostRows = Kokkos::View<double* [D], Kokkos::LayoutRight, Kokkos::HostSpace>;
template <int D>
using Rows = Kokkos::View<double* [D], Kokkos::LayoutRight, Exec::memory_space>;
using Ids = Kokkos::View<int*, Exec::memory_space>;

namespace {

int rank_ = 0, ranks_ = 1;
long long failures_ = 0;

void expect(bool ok, const std::string& what) {
    if (ok) return;
    if (failures_++ < 20) std::printf("  rank %d: FAIL %s\n", rank_, what.c_str());
}

// The reference: faces by (lower id, higher id) with the area vector from lower to higher, and volumes.
template <int D>
struct Reference {
    std::map<std::pair<int, int>, std::array<double, D>> faces;
    std::vector<double> volume;
};

template <int D>
Reference<D> reference(const ep::BoxN<D>& box, const HostRows<D>& x) {
    voronoi::Mesh<D> mesh(Exec{}, box);
    Rows<D> device("reference_x", x.extent(0));
    Kokkos::deep_copy(device, x);
    mesh.update(device);
    mesh.update_cells();
    Reference<D> r;
    const auto owner = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.owner());
    const auto neighbour = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.neighbour());
    const auto area = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.area());
    const auto volume = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.volume());
    for (int f = 0; f < mesh.faces(); ++f) {
        std::array<double, D> a{};
        for (int c = 0; c < D; ++c) a[c] = area(f, c);
        r.faces[{owner(f), neighbour(f)}] = a;
    }
    r.volume.assign(volume.data(), volume.data() + volume.extent(0));
    return r;
}

template <int D>
double mean_spacing(const ep::BoxN<D>& box, int n) {
    if constexpr (D == 3) return std::cbrt(box.volume() / n);
    return std::sqrt(box.volume() / n);
}

template <int D>
double area_scale(double spacing) {
    if constexpr (D == 3) return spacing * spacing;
    return spacing;
}

// One distributed mesh against the reference of the same positions (all of them, by global id, in `all`).
template <int D>
void compare(voronoi::DistributedMeshN<D, Exec>& mesh, const Ids& id, const ep::BoxN<D>& box, const HostRows<D>& all,
             const std::string& name) {
    const Reference<D> ref = reference<D>(box, all);
    const int n = static_cast<int>(all.extent(0));
    const double spacing = mean_spacing<D>(box, n), tiny = 1e-9 * area_scale<D>(spacing);
    long long owned = mesh.owned(), total = 0;
    MPI_Allreduce(&owned, &total, 1, MPI_LONG_LONG, MPI_SUM, mesh.communicator());
    expect(total == n, name + ": owned particles sum to " + std::to_string(total) + " of " + std::to_string(n));
    double volume = 0;
    if (mesh.has_mesh()) {
        auto& local = mesh.mesh();
        local.update_cells();
        // Ghost ids from their owners; every particle then sits where its id says.
        Ids ids("ids", mesh.size());
        Kokkos::deep_copy(Kokkos::subview(ids, std::make_pair(0, mesh.owned())), id);
        mesh.exchange(ids);
        const auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, ids);
        const auto at = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, local.positions());
        long long misplaced = 0;
        for (int i = 0; i < mesh.size(); ++i)
            for (int a = 0; a < D; ++a) {
                const double global = ep::snap(all(gid(i), a), box, a) * box.step;
                double d = at(i, a) + mesh.origin(a) - global;
                d -= box.side[a] * std::round(d / box.side[a]);
                misplaced += std::abs(d) > 1e-12 * box.side[a] && i < mesh.owned();
                // A ghost may have left the rank's box and wrapped; owned ones are checked strictly.
            }
        expect(misplaced == 0,
               name + ": " + std::to_string(misplaced) + " owned coordinates off their global positions");
        const auto owner = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, local.owner());
        const auto neighbour = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, local.neighbour());
        const auto area = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, local.area());
        const auto cell = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, local.volume());
        // Faces of owned cells with a nonzero area, against the reference's, and the reference's against them.
        long long extra = 0, wrong = 0, seen = 0, expected = 0;
        std::vector<int> count(mesh.owned(), 0);
        for (int f = 0; f < local.faces(); ++f) {
            const int o = owner(f), q = neighbour(f);
            if (o >= mesh.owned() && q >= mesh.owned()) continue;
            double a[D], mag2 = 0;
            for (int c = 0; c < D; ++c) a[c] = area(f, c), mag2 += a[c] * a[c];
            const double size = std::sqrt(mag2);
            const bool flip = gid(o) > gid(q);
            const auto found = ref.faces.find({std::min(gid(o), gid(q)), std::max(gid(o), gid(q))});
            if (found == ref.faces.end()) {
                extra += size > tiny;
                continue;
            }
            double off = 0;
            for (int c = 0; c < D; ++c) off = std::max(off, std::abs((flip ? -a[c] : a[c]) - found->second[c]));
            wrong += off > tiny;
            if (o < mesh.owned()) ++count[o];
            if (q < mesh.owned()) ++count[q];
            ++seen;
        }
        std::vector<int> wanted(n, 0);
        for (const auto& face : ref.faces) {
            double mag2 = 0;
            for (int c = 0; c < D; ++c) mag2 += face.second[c] * face.second[c];
            if (std::sqrt(mag2) <= tiny) continue;
            ++wanted[face.first.first], ++wanted[face.first.second];
        }
        long long missing = 0, off_volume = 0;
        for (int i = 0; i < mesh.owned(); ++i) {
            missing += count[i] < wanted[gid(i)];
            expected += wanted[gid(i)];
            off_volume += !(std::abs(cell(i) / ref.volume[gid(i)] - 1) < 1e-9);
            volume += cell(i);
        }
        expect(extra == 0, name + ": " + std::to_string(extra) + " faces of owned cells the reference does not have");
        expect(wrong == 0, name + ": " + std::to_string(wrong) + " face areas differ from the reference");
        expect(missing == 0, name + ": " + std::to_string(missing) + " owned cells lack faces of the reference");
        expect(off_volume == 0, name + ": " + std::to_string(off_volume) + " owned volumes differ from the reference");
        (void)seen, (void)expected;
        // accumulate: every ghost adds one to its owner, so the owners' sums count the ghosts.
        Kokkos::View<double*, Exec::memory_space> ones("ones", mesh.size());
        Kokkos::deep_copy(ones, 1.0);
        mesh.accumulate(ones);
        double copies = 0;
        const int own = mesh.owned();
        Kokkos::parallel_reduce(
            "test::copies", Kokkos::RangePolicy<Exec>(0, own), KOKKOS_LAMBDA(int i, double& s) { s += ones(i) - 1; },
            copies);
        double all_copies = 0, all_ghosts = 0, ghosts = mesh.ghosts();
        MPI_Allreduce(&copies, &all_copies, 1, MPI_DOUBLE, MPI_SUM, mesh.communicator());
        MPI_Allreduce(&ghosts, &all_ghosts, 1, MPI_DOUBLE, MPI_SUM, mesh.communicator());
        expect(all_copies == all_ghosts, name + ": accumulate returned " + std::to_string(all_copies) + " of " +
                                             std::to_string(all_ghosts) + " ghost rows");
    } else {
        Kokkos::View<double*, Exec::memory_space> none("ones", 0);
        Ids ids("ids", 0);
        mesh.exchange(ids);
        mesh.accumulate(none);
        double zero = 0, sum = 0;
        MPI_Allreduce(&zero, &sum, 1, MPI_DOUBLE, MPI_SUM, mesh.communicator());
        MPI_Allreduce(&zero, &sum, 1, MPI_DOUBLE, MPI_SUM, mesh.communicator());
    }
    double filled = 0;
    MPI_Allreduce(&volume, &filled, 1, MPI_DOUBLE, MPI_SUM, mesh.communicator());
    expect(std::abs(filled / box.volume() - 1) < 1e-10,
           name + ": owned volumes fill " + std::to_string(filled / box.volume()) + " of the box");
}

// All positions by global id, on every rank, from the ranks' rows.
template <int D>
HostRows<D> gather(MPI_Comm comm, const Rows<D>& x, const Ids& id, int n) {
    const auto xs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, x);
    const auto ids = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, id);
    constexpr int stride = D + 1;
    std::vector<double> mine(stride * ids.extent(0));
    for (std::size_t i = 0; i < ids.extent(0); ++i) {
        mine[stride * i] = ids(i);
        for (int a = 0; a < D; ++a) mine[stride * i + 1 + a] = xs(i, a);
    }
    std::vector<int> counts(ranks_), starts(ranks_);
    int count = static_cast<int>(mine.size());
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    for (int r = 0, at = 0; r < ranks_; at += counts[r++]) starts[r] = at;
    std::vector<double> every(stride * static_cast<std::size_t>(n));
    MPI_Allgatherv(mine.data(), count, MPI_DOUBLE, every.data(), counts.data(), starts.data(), MPI_DOUBLE, comm);
    HostRows<D> all("all", n);
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < D; ++a) all(static_cast<int>(every[stride * i]), a) = every[stride * i + 1 + a];
    return all;
}

// Runs a case: particles dealt to the ranks by id (so the first update moves nearly all of them), `steps` steps of a
// smooth flow of `move` spacings, each compared with the reference.
template <int D>
void run(const std::string& name, const ep::BoxN<D>& box, const HostRows<D>& start, int steps, double move,
         const voronoi::DistributedOptions& options = {}) {
    const int n = static_cast<int>(start.extent(0));
    std::vector<int> mine;
    for (int i = 0; i < n; ++i)
        if (i % ranks_ == rank_) mine.push_back(i);
    Rows<D> x("x", mine.size());
    Ids id("id", mine.size());
    {
        auto xs = Kokkos::create_mirror_view(x);
        auto ids = Kokkos::create_mirror_view(id);
        for (std::size_t j = 0; j < mine.size(); ++j) {
            ids(j) = mine[j];
            for (int a = 0; a < D; ++a) xs(j, a) = start(mine[j], a);
        }
        Kokkos::deep_copy(x, xs);
        Kokkos::deep_copy(id, ids);
    }
    voronoi::DistributedMeshN<D, Exec> mesh(MPI_COMM_WORLD, Exec{}, box, options);
    const double spacing = mean_spacing<D>(box, n);
    int imports = 0, most_rounds = 0;
    long long ghosts = 0;
    for (int step = 0; step <= steps; ++step) {
        if (step > 0) {
            const double amplitude = move * spacing, pi2 = 6.283185307179586;
            double side[D];
            for (int a = 0; a < D; ++a) side[a] = box.side[a];
            const double phase = 0.37 * step;
            Kokkos::parallel_for(
                "test::flow", Kokkos::RangePolicy<Exec>(0, x.extent(0)), KOKKOS_LAMBDA(int i) {
                    const double u = x(i, 0) / side[0], v = x(i, 1) / side[1];
                    double d[D];
                    if constexpr (D == 3) {
                        const double w = x(i, 2) / side[2];
                        d[0] = Kokkos::sin(pi2 * (v + phase)) + 0.5 * Kokkos::cos(pi2 * 2 * w);
                        d[1] = Kokkos::sin(pi2 * (w - phase)) + 0.5 * Kokkos::cos(pi2 * 2 * u);
                        d[2] = Kokkos::sin(pi2 * (u + phase)) + 0.5 * Kokkos::cos(pi2 * 2 * v);
                    } else {
                        d[0] = Kokkos::sin(pi2 * (v + phase)) + 0.5 * Kokkos::cos(pi2 * 2 * u);
                        d[1] = Kokkos::sin(pi2 * (u - phase)) + 0.5 * Kokkos::cos(pi2 * 2 * v);
                    }
                    for (int a = 0; a < D; ++a) {
                        double p = x(i, a) + amplitude * d[a] / 1.5;
                        p -= side[a] * Kokkos::floor(p / side[a]);
                        x(i, a) = p < side[a] ? p : 0.0;
                    }
                });
        }
        const voronoi::DistributedReport report = mesh.update(x);
        if (report.redistributed) {
            mesh.redistribute(x);
            mesh.redistribute(id);
        }
        expect(static_cast<int>(x.extent(0)) == mesh.owned(), name + ": rows after redistribute");
        imports += report.imported;
        most_rounds = std::max(most_rounds, report.rounds);
        ghosts = mesh.ghosts();
        compare<D>(mesh, id, box, gather<D>(MPI_COMM_WORLD, x, id, n), name + " step " + std::to_string(step));
    }
    if (options.always_import) expect(imports == steps + 1, name + ": an import at every update");
    long long local[2] = {failures_, ghosts}, all[2];
    MPI_Allreduce(local, all, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (rank_ == 0)
        std::printf("%-28s n %7d steps %3d imports %3d rounds<= %d ghosts/owned %.2f  %s\n", name.c_str(), n, steps,
                    imports, most_rounds, static_cast<double>(all[1]) / n, all[0] == 0 ? "PASS" : "FAIL");
}

template <int D>
HostRows<D> uniform(int n, const ep::BoxN<D>& box, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    HostRows<D> x("x", n);
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < D; ++a) x(i, a) = u(rng) * box.side[a];
    return x;
}

// Gaussian clumps over a thin background: densities far apart, so ranks need ghost layers of different widths.
template <int D>
HostRows<D> clustered(int n, const ep::BoxN<D>& box, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> g(0, 0.03);
    HostRows<D> x = uniform<D>(n, box, seed + 1);
    double centre[6][D];
    for (auto& c : centre)
        for (double& v : c) v = u(rng);
    for (int i = 0; i < n; ++i) {
        if (i % 5 == 0) continue;  // a fifth stays background
        for (int a = 0; a < D; ++a) {
            double p = centre[i % 6][a] + g(rng);
            p -= std::floor(p);
            x(i, a) = p * box.side[a];
        }
    }
    return x;
}

HostRows<3> lattice3d(int m, const ep::BoxN<3>& box) {
    HostRows<3> x("x", m * m * m);
    for (int i = 0; i < m * m * m; ++i) {
        const int c[3] = {i % m, i / m % m, i / (m * m)};
        for (int a = 0; a < 3; ++a) x(i, a) = (c[a] + 0.5) / m * box.side[a];
    }
    return x;
}

HostRows<2> lattice2d(int m, const ep::BoxN<2>& box) {
    HostRows<2> x("x", m * m);
    for (int i = 0; i < m * m; ++i) {
        const int c[2] = {i % m, i / m};
        for (int a = 0; a < 2; ++a) x(i, a) = (c[a] + 0.5) / m * box.side[a];
    }
    return x;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks_);
    long long all = 0;
    {
        Kokkos::ScopeGuard guard(argc, argv);
        const std::string only = argc > 1 ? argv[1] : "";
        auto wanted = [&](const char* name) { return only.empty() || only == name; };
        voronoi::DistributedOptions thin;
        thin.halo = 0.5, thin.skin = 0.25;  // a first guess far too thin: the layers must grow
        voronoi::DistributedOptions every;
        every.always_import = true;  // 5 imports in 5 steps
        // 3D cases
        if (wanted("uniform")) run<3>("uniform", ep::Box(1.0), uniform<3>(12000, ep::Box(1.0), 1), 0, 0);
        if (wanted("clustered")) run<3>("clustered", ep::Box(1.0), clustered<3>(16000, ep::Box(1.0), 2), 0, 0);
        if (wanted("box"))
            run<3>("box 1 x 2 x 0.5", ep::Box(1.0, 2.0, 0.5), uniform<3>(12000, ep::Box(1.0, 2.0, 0.5), 3), 0, 0);
        if (wanted("lattice")) run<3>("lattice", ep::Box(1.0), lattice3d(20, ep::Box(1.0)), 0, 0);
        if (wanted("flow")) run<3>("flow 0.1", ep::Box(1.0), uniform<3>(12000, ep::Box(1.0), 4), 30, 0.1);
        if (wanted("flow_clustered"))
            run<3>("flow 0.1 clustered", ep::Box(1.0), clustered<3>(16000, ep::Box(1.0), 5), 20, 0.1);
        if (wanted("thin")) run<3>("thin first guess", ep::Box(1.0), uniform<3>(12000, ep::Box(1.0), 6), 3, 0.1, thin);
        if (wanted("always"))
            run<3>("import every step", ep::Box(1.0), uniform<3>(12000, ep::Box(1.0), 8), 5, 0.1, every);
        // 2D cases
        if (wanted("uniform2d")) run<2>("2D uniform", ep::BoxN<2>(1.0), uniform<2>(8000, ep::BoxN<2>(1.0), 11), 0, 0);
        if (wanted("clustered2d"))
            run<2>("2D clustered", ep::BoxN<2>(1.0), clustered<2>(10000, ep::BoxN<2>(1.0), 12), 0, 0);
        if (wanted("box2d"))
            run<2>("2D box 1 x 2", ep::BoxN<2>(1.0, 2.0), uniform<2>(8000, ep::BoxN<2>(1.0, 2.0), 13), 0, 0);
        if (wanted("lattice2d")) run<2>("2D lattice", ep::BoxN<2>(1.0), lattice2d(64, ep::BoxN<2>(1.0)), 0, 0);
        if (wanted("flow2d")) run<2>("2D flow 0.1", ep::BoxN<2>(1.0), uniform<2>(6000, ep::BoxN<2>(1.0), 14), 25, 0.1);
        if (wanted("thin2d"))
            run<2>("2D thin first guess", ep::BoxN<2>(1.0), uniform<2>(6000, ep::BoxN<2>(1.0), 16), 3, 0.1, thin);
        if (wanted("always2d"))
            run<2>("2D import every step", ep::BoxN<2>(1.0), uniform<2>(6000, ep::BoxN<2>(1.0), 18), 5, 0.1, every);
        MPI_Allreduce(&failures_, &all, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (rank_ == 0) std::printf("distributed_test on %d ranks: %s\n", ranks_, all == 0 ? "PASS" : "FAIL");
    }
    MPI_Finalize();
    return all == 0 ? 0 : 1;
}
