// Bench for voronoi::DistributedMesh, not a test: every rank makes `cells` points, then `steps` steps of a flow.
// Usage: mpirun -n <ranks> distributed_bench <cells per rank> [steps=20] [move=0.1] [--clustered] [--skin=<s>]
//        [--halo=<h>] [--gpu-aware]; same `cells` on 1, 2, 4, ... ranks is weak scaling (docs/distributed.md).
#include "distributed_mesh.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

namespace {

using Exec = Kokkos::DefaultExecutionSpace;
using Rows = Kokkos::View<double* [3], Kokkos::LayoutRight, Exec::memory_space>;

// The value of `--name=value` in argv, else `fallback`.
double option(int argc, char** argv, const char* name, double fallback) {
    const std::size_t length = std::strlen(name);
    for (int a = 1; a < argc; ++a)
        if (std::strncmp(argv[a], name, length) == 0 && argv[a][length] == '=') return std::stod(argv[a] + length + 1);
    return fallback;
}
bool has(int argc, char** argv, const char* name) {
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], name) == 0) return true;
    return false;
}

// The sum and the largest over the ranks.
void over_ranks(double mine, double& sum, double& most) {
    MPI_Allreduce(&mine, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&mine, &most, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
}

int run(int argc, char** argv, int rank, int ranks) {
    if (argc < 2) {
        if (rank == 0)
            std::printf(
                "usage: distributed_bench <cells per rank> [steps=20] [move=0.1] [--clustered] [--skin=] [--halo=] "
                "[--gpu-aware]\n");
        return 1;
    }
    const int cells = std::stoi(argv[1]);
    const int steps = argc > 2 && argv[2][0] != '-' ? std::stoi(argv[2]) : 20;
    const double move = argc > 3 && argv[3][0] != '-' ? std::stod(argv[3]) : 0.1;
    voronoi::DistributedOptions options;
    options.skin = option(argc, argv, "--skin", options.skin);
    options.halo = option(argc, argv, "--halo", options.halo);
    options.gpu_aware_mpi = has(argc, argv, "--gpu-aware");
    const bool clustered = has(argc, argv, "--clustered");
    Rows x("x", cells);
    {
        auto host = Kokkos::create_mirror_view(x);
        std::mt19937_64 rng(1000 + rank);
        std::uniform_real_distribution<double> u(0, 1);
        std::normal_distribution<double> g(0, 0.04);
        std::mt19937_64 shared(7);  // the same clump centres on every rank
        double centre[8][3];
        for (auto& c : centre)
            for (double& v : c) v = u(shared);
        for (int i = 0; i < cells; ++i)
            for (int a = 0; a < 3; ++a) {
                double p = u(rng);
                if (clustered && i % 4 != 0) p = centre[i % 8][a] + g(rng), p -= std::floor(p);
                host(i, a) = p;
            }
        Kokkos::deep_copy(x, host);
    }
    const double total = static_cast<double>(cells) * ranks, spacing = std::cbrt(1.0 / total);
    voronoi::DistributedMesh<Exec> mesh(MPI_COMM_WORLD, Exec{}, exact_predicates::Box(1.0), options);
    MPI_Barrier(MPI_COMM_WORLD);
    double clock = MPI_Wtime();
    voronoi::DistributedReport report = mesh.update(x);
    mesh.redistribute(x);
    MPI_Barrier(MPI_COMM_WORLD);
    const double build = MPI_Wtime() - clock;
    double sum, most, ghosts_sum, ghosts_most;
    over_ranks(mesh.owned(), sum, most);
    over_ranks(mesh.ghosts(), ghosts_sum, ghosts_most);
    if (rank == 0)
        std::printf(
            "build: ranks=%d cells=%.0f s=%.3f Mcells_s=%.3f rounds=%d fullest_rank=%.3f ghosts_per_owned=%.3f\n",
            ranks, total, build, total / build / 1e6, report.rounds, most * ranks / sum, ghosts_sum / sum);
    const voronoi::DistributedTimings before = mesh.timings();
    int imports = 0;
    long long flips = 0;
    clock = MPI_Wtime();
    for (int step = 1; step <= steps; ++step) {
        const double amplitude = move * spacing / 1.5, pi2 = 6.283185307179586, phase = 0.37 * step;
        Kokkos::parallel_for(
            "bench::flow", Kokkos::RangePolicy<Exec>(0, x.extent(0)), KOKKOS_LAMBDA(int i) {
                const double u = x(i, 0), v = x(i, 1), w = x(i, 2);
                const double d[3] = {Kokkos::sin(pi2 * (v + phase)) + 0.5 * Kokkos::cos(pi2 * 2 * w),
                                     Kokkos::sin(pi2 * (w - phase)) + 0.5 * Kokkos::cos(pi2 * 2 * u),
                                     Kokkos::sin(pi2 * (u + phase)) + 0.5 * Kokkos::cos(pi2 * 2 * v)};
                for (int a = 0; a < 3; ++a) {
                    double p = x(i, a) + amplitude * d[a];
                    p -= Kokkos::floor(p);
                    x(i, a) = p < 1 ? p : 0.0;
                }
            });
        report = mesh.update(x);
        if (report.redistributed) mesh.redistribute(x);
        if (mesh.has_mesh()) mesh.mesh().update_cells();
        imports += report.imported;
        flips += report.local.flips;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double wall = MPI_Wtime() - clock;
    if (steps > 0) {
        const voronoi::DistributedTimings now = mesh.timings();
        double t[4], worst;
        over_ranks(now.ghosts - before.ghosts, t[0], worst);
        over_ranks(now.mesh - before.mesh, t[1], worst);
        over_ranks(now.check - before.check, t[2], worst);
        over_ranks(now.renew - before.renew, t[3], worst);
        over_ranks(mesh.ghosts(), ghosts_sum, ghosts_most);
        over_ranks(mesh.owned(), sum, most);
        if (rank == 0)
            std::printf(
                "steps: ranks=%d cells=%.0f steps=%d move=%.3g s_per_step=%.4f Mcells_s=%.3f imports=%d "
                "share_ghosts=%.3f share_mesh=%.3f share_check=%.3f share_renew=%.3f fullest_rank=%.3f "
                "ghosts_per_owned=%.3f\n",
                ranks, total, steps, move, wall / steps, total * steps / wall / 1e6, imports, t[0] / (wall * ranks),
                t[1] / (wall * ranks), t[2] / (wall * ranks), t[3] / (wall * ranks), most * ranks / sum,
                ghosts_sum / sum);
    }
    (void)flips;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 1, status = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    {
        Kokkos::ScopeGuard guard(argc, argv);
        status = run(argc, argv, rank, ranks);
    }
    MPI_Finalize();
    return status;
}
