// Full rebuild by clipping on jittered, random, lattice, clustered and halo points and the surface input of #60:
// certified cells that fill the box with consistent faces; thread, warp and exact kernels agree; volumes_and_centroids
// gives the full rebuild's bits. Exercises shell_voronoi::construct / construct_warp / volumes_and_centroids.

#include "check.hpp"
#include "clipping_cases.hpp"
#include "support.hpp"

#include <cmath>
#include <limits>
#include <sstream>
#include <type_traits>

namespace {
uint64_t g_last_big_slabs_bytes = 0;
void on_big_slabs_alloc(Kokkos_Profiling_SpaceHandle, const char* label, const void*, uint64_t size) {
    if (label && std::string(label) == "shell_big_slabs") g_last_big_slabs_bytes = size;
}
}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    using namespace support;
    Check check;
    const Exec exec;
    // Windowed big-cell slab construction (max_big_slabs = 3 across 10 overflow/deferred cells) matches single-slab-batch bits,
    // and caps slab allocation strictly to min(count, max_big_slabs) * sizeof(BigCell).
    {
        using BigRounded = shell_voronoi::detail::RoundedCell<shell_voronoi::big_planes, shell_voronoi::big_vertices>;
        const int m = 512;
        const Positions x = to_device(make_points("jittered", m));
        const auto grid = shell_voronoi::make_grid(cell_list(x));
        const auto stencil = shell_voronoi::make_stencil(exec);
        Kokkos::Tools::Experimental::set_allocate_data_callback(&on_big_slabs_alloc);
        auto run_big_window = [&](int win, uint64_t& alloc_bytes) {
            auto cells = shell_voronoi::Cells<Memory>::volumes_only(m);
            shell_voronoi::construct(exec, grid, cells);
            auto h_stat = to_host(cells.status);
            auto h_vol = to_host(cells.volume);
            auto h_ord = to_host(grid.order);
            for (int t = 0; t < 10; ++t) {
                const int pid = h_ord(t);
                h_stat(pid) = (t % 2 == 0) ? shell_voronoi::vertex_overflow : shell_voronoi::deferred;
                h_vol(pid) = -1.0;
            }
            for (int t = 10; t < m; ++t) h_vol(h_ord(t)) = -42.0;  // sentinel: untouched slots must NOT be rewritten!
            Kokkos::deep_copy(cells.status, h_stat);
            Kokkos::deep_copy(cells.volume, h_vol);
            g_last_big_slabs_bytes = 0;
            const bool ran =
                shell_voronoi::detail::construct_big<BigRounded>(exec, grid, stencil, cells, {}, win);
            alloc_bytes = g_last_big_slabs_bytes;
            check.expect(ran, "construct_big ran for win=" + std::to_string(win));
            return cells;
        };
        uint64_t bytes_one = 0, bytes_multi = 0, bytes_exact_div = 0;
        const auto one = run_big_window(2048, bytes_one);
        const auto multi = run_big_window(3, bytes_multi);
        const auto exact_div = run_big_window(5, bytes_exact_div);
        Kokkos::Tools::Experimental::set_allocate_data_callback(nullptr);
        check.expect(bytes_one == 10 * sizeof(BigRounded) && bytes_multi == 3 * sizeof(BigRounded) &&
                         bytes_exact_div == 5 * sizeof(BigRounded),
                     "construct_big caps shell_big_slabs allocation to min(count, max_big_slabs) (" +
                         std::to_string(bytes_one) + ", " + std::to_string(bytes_multi) + ", " +
                         std::to_string(bytes_exact_div) + " B)");
        const auto v0 = to_host(one.volume), v1 = to_host(multi.volume), v2 = to_host(exact_div.volume);
        const auto c0 = to_host(one.centroid), c1 = to_host(multi.centroid), c2 = to_host(exact_div.centroid);
        const auto s0 = to_host(one.status), s1 = to_host(multi.status), s2 = to_host(exact_div.status);
        const auto ord = to_host(grid.order);
        int bad = 0;
        for (int t = 0; t < m; ++t) {
            const int i = ord(t);
            const bool active = t < 10;
            bad += s0(i) != shell_voronoi::ok || s1(i) != shell_voronoi::ok || s2(i) != shell_voronoi::ok ||
                   (active ? (v0(i) <= 0.0) : (v0(i) != -42.0 || v1(i) != -42.0 || v2(i) != -42.0)) ||
                   v0(i) != v1(i) || v0(i) != v2(i) || c0(i, 0) != c1(i, 0) || c0(i, 1) != c1(i, 1) ||
                   c0(i, 2) != c1(i, 2) || c0(i, 0) != c2(i, 0) || c0(i, 1) != c2(i, 1) || c0(i, 2) != c2(i, 2);
        }
        check.expect(bad == 0, "windowed construct_big (max_big_slabs=3) matches single-batch bits (" +
                                   std::to_string(bad) + " differ)");
        // Guard against non-positive max_big_slabs (prevents infinite loop):
        bool threw = false;
        try {
            (void)shell_voronoi::detail::construct_big<BigRounded>(exec, grid, stencil, one, {}, 0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check.expect(threw, "construct_big rejects non-positive max_big_slabs=0");

        // ExactCell + listed subset + both face-output and ring-output across multi-window construct_big (win=3 vs win=2048):
        using BigExact = shell_voronoi::detail::ExactCell<shell_voronoi::big_planes, shell_voronoi::big_vertices>;
        Kokkos::View<int*, Memory> sub_slots("sub_slots", 16);
        Kokkos::View<char*, Memory> sub_listed("sub_listed", m);
        auto h_slots = to_host(sub_slots);
        auto h_listed = to_host(sub_listed);
        auto h_ord = to_host(grid.order);
        for (int s = 0; s < 16; ++s) {
            h_slots(s) = 3 * s;
            h_listed(h_ord(3 * s)) = 1;
        }
        Kokkos::deep_copy(sub_slots, h_slots);
        Kokkos::deep_copy(sub_listed, h_listed);
        const shell_voronoi::Selection<Memory> sub_sel{sub_slots, sub_listed};
        auto init_subset_status = [&](auto& cells) {
            auto h_st = to_host(cells.status);
            for (int s = 0; s < 16; ++s) {
                if (s < 11)
                    h_st(h_ord(3 * s)) = (s % 3 == 0) ? shell_voronoi::plane_overflow
                                                      : (s % 3 == 1 ? shell_voronoi::vertex_overflow
                                                                    : shell_voronoi::deferred);
                else
                    h_st(h_ord(3 * s)) = shell_voronoi::ok;
            }
            Kokkos::deep_copy(cells.status, h_st);
        };
        auto run_exact_faces_window = [&](int win) {
            shell_voronoi::Cells<Memory> cells(m, false);
            init_subset_status(cells);
            const bool ran = shell_voronoi::detail::construct_big<BigExact>(exec, grid, stencil, cells, sub_sel, win);
            check.expect(ran, "ExactCell listed+faces construct_big ran for win=" + std::to_string(win));
            return cells;
        };
        auto run_exact_ring_window = [&](int win) {
            auto cells = shell_voronoi::Cells<Memory>::with_rings(m, 64LL * m);
            init_subset_status(cells);
            const bool ran = shell_voronoi::detail::construct_big<BigExact>(exec, grid, stencil, cells, sub_sel, win);
            check.expect(ran, "ExactCell listed+rings construct_big ran for win=" + std::to_string(win));
            return cells;
        };
        const auto exf_one = run_exact_faces_window(2048);
        const auto exf_win = run_exact_faces_window(3);
        const auto fo1 = owned_faces(exf_one), fo2 = owned_faces(exf_win);
        check.expect(fo1.start == fo2.start &&
                         std::memcmp(fo1.neighbour.data(), fo2.neighbour.data(), fo1.neighbour.size() * sizeof(int)) == 0 &&
                         std::memcmp(fo1.area.data(), fo2.area.data(), fo1.area.size() * sizeof(double)) == 0 &&
                         std::memcmp(fo1.centroid.data(), fo2.centroid.data(), fo1.centroid.size() * sizeof(double)) == 0,
                     "windowed ExactCell listed+faces construct_big (win=3) matches single-batch faces bit-for-bit");
        const auto exr_one = run_exact_ring_window(2048);
        const auto exr_win = run_exact_ring_window(3);
        std::vector<long long> rs1, rs2;
        const auto r1 = ring_entries(exr_one, rs1), r2 = ring_entries(exr_win, rs2);
        const auto ev1 = to_host(exr_one.volume), ev2 = to_host(exr_win.volume);
        check.expect(rs1 == rs2 && std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(int)) == 0 &&
                         std::memcmp(ev1.data(), ev2.data(), m * sizeof(double)) == 0,
                     "windowed ExactCell listed+rings construct_big (win=3) matches single-batch rings & volumes bit-for-bit");
    }
    if (argc > 1 && std::string(argv[1]) == "--fast-big") return check.failed() != 0;
    const int n = 4096;
    for (const std::string kind : {"jittered", "uniform", "lattice", "clustered", "halo"}) {
        std::cout << kind << ":\n";
        const Positions x = to_device(make_points(kind, n));
        const auto list = cell_list(x);
        const auto grid = shell_voronoi::make_grid(list);

        // Thread (construct) and warp (construct_warp) kernels, each validated on its own by support::check_cells.
        shell_voronoi::Cells<Memory> thread(n, true), warp(n, true);
        shell_voronoi::construct(exec, grid, thread);
        shell_voronoi::construct_warp(exec, grid, warp);
        for (const auto& [name, cells] : {std::pair{"thread", thread}, std::pair{"warp", warp}}) {
            std::ostringstream summary;
            const bool valid = check_cells(cells, x, summary) == 0;
            std::string details = summary.str();
            details.pop_back();
            check.expect(valid, std::string(name) + " kernel cells valid\n" + details);
        }
        const Reference reference = by_particle(thread);
        const Difference d = compare(reference, by_particle(warp));
        auto agree = [](const Difference& x) {
            return " (" + std::to_string(x.neighbours) + " neighbour sets, volumes " + sci(x.volume) + ")";
        };
        check.expect(d.neighbours == 0 && d.volume < 1e-12, "warp and thread cells agree" + agree(d));

        // The exact per-thread kernel (the start's patch) gives the same cells.
        shell_voronoi::Cells<Memory> exact(n, false);
        shell_voronoi::construct(exec, grid, exact, {}, true);
        const Difference e = compare(reference, by_particle(exact));
        check.expect(e.neighbours == 0 && e.volume < 1e-12, "exact and thread cells agree" + agree(e));

        // A base grid twice as coarse: other slots, the same cells.
        const auto coarse = cell_list(x, 1.0, 2.0);
        shell_voronoi::Cells<Memory> cells(n, false);
        shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(coarse), cells);
        const Difference c = compare(reference, by_particle(cells));
        check.expect(c.neighbours == 0 && c.volume < 1e-12, "coarser base grid gives the same cells" + agree(c));

        // A face pool for one face of one cell grows to what the build needs.
        shell_voronoi::Cells<Memory> small(n, false, 1, 1);
        shell_voronoi::construct_warp(exec, grid, small);
        const Difference w = compare(reference, by_particle(small));
        check.expect(small.capacity() > n && w.neighbours == 0 && w.volume < 1e-12,
                     "a small face pool grows to " + std::to_string(double(small.capacity()) / n) +
                         " faces per cell, same cells");
    }

    // #60: rounded clipping refused cell 255 of these surface points (OpenMP); every kernel now certifies every cell, and
    // the cells agree with the exact kernel's.
    {
        Points points;
        for (const auto& k : clipping_cases::surface_953)
            points.push_back({std::ldexp(k[0], -30), std::ldexp(k[1], -30), std::ldexp(k[2], -30)});
        const int m = static_cast<int>(points.size());
        const Positions x = to_device(points);
        const auto grid = shell_voronoi::make_grid(cell_list(x));
        shell_voronoi::Cells<Memory> thread(m, true), warp(m, true), exact(m, false);
        shell_voronoi::construct(exec, grid, thread);
        shell_voronoi::construct_warp(exec, grid, warp);
        shell_voronoi::construct(exec, grid, exact, {}, true);
        const Reference reference = by_particle(exact);
        for (const auto& [name, cells] : {std::pair{"thread", thread}, std::pair{"warp", warp}}) {
            std::ostringstream summary;
            const bool valid = check_cells(cells, x, summary) == 0;
            std::string details = summary.str();
            details.pop_back();
            const Difference d = compare(reference, by_particle(cells));
            check.expect(valid && d.neighbours == 0 && d.volume < 1e-12,
                         std::string("#60 surface case: ") + name +
                             " kernel certifies every cell and agrees with the exact (" + std::to_string(d.neighbours) +
                             " neighbour sets, volumes " + sci(d.volume) + ")\n" + details);
        }
    }

    // #60 at full size: the surface input, 64³ on a GPU (32³ on the host, in CI time), every cell certified and checked.
    {
        const bool device = !std::is_same_v<Exec, Kokkos::DefaultHostExecutionSpace>;
        const int m = device ? 262144 : 32768;
        const Positions x = to_device(make_points("surface", m));
        shell_voronoi::Cells<Memory> cells(m, true);
        shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(cell_list(x)), cells);
        std::ostringstream summary;
        const bool valid = check_cells(cells, x, summary) == 0;
        std::string details = summary.str();
        details.pop_back();
        check.expect(valid,
                     "#60 surface input, " + std::to_string(m) + " points: every cell certified and valid\n" + details);
    }

    // Non-finite positions are never a candidate, so every other cell is the cell without them: the same neighbours and
    // volume (to the last bit unless the extra particles change the walk's grid levels nearby).
    {
        Points points = make_points("uniform", n);
        const Positions clean = to_device(points);
        points.push_back({std::nan(""), 0.5, 0.5});
        points.push_back({std::numeric_limits<double>::infinity(), 0.5, 0.5});
        const Positions dirty = to_device(points);
        for (const bool warp : {false, true}) {
            auto build = [&](const Positions& x) {
                shell_voronoi::Cells<Memory> cells(static_cast<int>(x.extent(0)), false);
                const auto list = cell_list(x);
                if (warp)
                    shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(list), cells);
                else
                    shell_voronoi::construct(exec, shell_voronoi::make_grid(list), cells);
                return by_particle(cells);
            };
            const Reference a = build(clean), b = build(dirty);
            long long differ = 0;
            for (int i = 0; i < n; ++i)
                differ += a.status[i] != b.status[i] || a.neighbours[i] != b.neighbours[i] ||
                          std::abs(a.volume[i] - b.volume[i]) > 1e-12 * a.volume[i];
            check.expect(differ == 0, std::string(warp ? "warp" : "thread") +
                                          " kernel: NaN and infinite particles are never candidates (" +
                                          std::to_string(differ) + " cells differ)");
        }
    }
    // Volumes and centroids only (volumes_and_centroids): the bits of a full rebuild's; on the GPU a rings build's too,
    // as every output routes a cell to the same kernel (#60). The host's thread kernel sums rings faces in id order.
    for (const std::string kind :
         {"jittered", "uniform", "clustered", "halo", "lattice", "wave", "cosmicweb", "fccsolid", "surface"}) {
        const Positions x = to_device(make_points(kind, 32 * 32 * 32));
        const int m = static_cast<int>(x.extent(0));  // the fcc solid rounds to whole unit cells
        neighbor_search::CellList<Exec> list;
        neighbor_search::configure(list, m, Box{}, std::cbrt(1.0 / m));
        neighbor_search::build(exec, list, x);
        shell_voronoi::Cells<Memory> full(m, false);
        shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(list), full);
        Kokkos::View<double*, Memory> volume("volume", m);
        Kokkos::View<double* [3], Memory> centroid("centroid", m);
        shell_voronoi::volumes_and_centroids(exec, Box{}, x, volume, centroid);
        const auto v0 = to_host(full.volume), v1 = to_host(volume);
        const auto c0 = to_host(full.centroid), c1 = to_host(centroid);
        auto differ = [&](const auto& v, const auto& c) {
            int count = 0;
            for (int i = 0; i < m; ++i)
                count += v0(i) != v(i) || c0(i, 0) != c(i, 0) || c0(i, 1) != c(i, 1) || c0(i, 2) != c(i, 2);
            return count;
        };
        const int volumes_only = differ(v1, c1);
        check.expect(volumes_only == 0, kind + ": volumes and centroids only, bits of the full rebuild (" +
                                            std::to_string(volumes_only) + " of " + std::to_string(m) +
                                            " cells differ)");
        if constexpr (std::is_same_v<Exec, Kokkos::DefaultHostExecutionSpace>) continue;
        auto ringed = shell_voronoi::Cells<Memory>::with_rings(m, 64LL * m);
        shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(list), ringed);
        const int rings = differ(to_host(ringed.volume), to_host(ringed.centroid));
        check.expect(rings == 0, kind + ": rings build, bits of the full rebuild's volumes and centroids (" +
                                     std::to_string(rings) + " of " + std::to_string(m) + " cells differ)");
    }
    return check.failed() != 0;
}
