#!/usr/bin/env python3
"""Apply the measurement probe to a voronoi-cpp tree: python3 probe.py <tree>. Off unless MEMPROF_PROBE or
MEMPROF_FORCE_REBUILD is set: a line per update_cells() with capacity against used, a rebuild on request. Nothing else changes. The tree stays dirty; the probe is not committed."""
import pathlib, sys
tree = pathlib.Path(sys.argv[1])

def sub(path, old, new):
    p = tree / path
    s = p.read_text()
    assert s.count(old) == 1, (path, old, s.count(old))
    p.write_text(s.replace(old, new))

sub('src/voronoi_construct/tet_repair.hpp', '    unsigned long long round = 0;\n};\n\nstruct Stats {',
    '    unsigned long long round = 0;\n    int probe_work_max = 0, probe_dirty_max = 0;\n};\n\nstruct Stats {')
sub('src/voronoi_construct/tet_repair.hpp', '        const int items = host(counter::work);\n',
    '        const int items = host(counter::work);\n        s.probe_work_max = Kokkos::max(s.probe_work_max, items);\n'
    '        s.probe_dirty_max = Kokkos::max(s.probe_dirty_max, dirty_count);\n')
sub('src/voronoi_construct/voronoi_mesh.hpp', '#include <algorithm>\n#include <array>\n',
    '#include <algorithm>\n#include <array>\n#include <cstdio>\n#include <cstdlib>\n')
sub('src/voronoi_construct/voronoi_mesh.hpp', '        cells_current_ = true;\n        lap(timer, timings, &Timings::cells);\n    }\n',
    '''        cells_current_ = true;
        lap(timer, timings, &Timings::cells);
        static const bool probe_on = std::getenv("MEMPROF_PROBE") != nullptr;
        if (probe_on) probe();
    }

    void probe() {
        exec_.fence();
        const int faces_now = faces();
        const auto length = tets_.ring_length;
        long long live = 0;
        Kokkos::parallel_reduce(
            "memprof::ring_live", Kokkos::RangePolicy<ExecSpace>(exec_, 0, faces_now),
            KOKKOS_LAMBDA(int f, long long& sum) { sum += length(f); }, live);
        int list_used = 0;
        Kokkos::deep_copy(exec_, Kokkos::View<int, Kokkos::HostSpace>(&list_used), Kokkos::subview(cells_.start, n_));
        exec_.fence();
        std::printf("probe: n=%d tets=%d free=%d tets_cap=%zu faces=%d area_cap=%zu rowner_cap=%zu rstart_cap=%zu "
                    "ring_used=%d ring_live=%lld pool_use=%zu pool_spare=%zu list=%d list_cap=%zu touched=%d touched_cap=%zu "
                    "work_max=%d dirty_max=%d work_cap=%zu stuck_cap=%zu weights_cap=%zu\\n",
                    n_, state_.count, state_.free_count, state_.alive.extent(0), faces_now, geometry_.area.extent(0),
                    rings_.owner.extent(0), rings_.start.extent(0), rings_.used, live, rings_.pool[rings_.in_use].extent(0),
                    rings_.pool[1 - rings_.in_use].extent(0), list_used, cells_.face.extent(0), state_.touched_entries,
                    state_.touched_list.extent(0), state_.probe_work_max, state_.probe_dirty_max, state_.work.extent(0),
                    state_.stuck.extent(0), weights_.extent(0));
        std::fflush(stdout);
        state_.probe_work_max = state_.probe_dirty_max = 0;
    }
''')
# MEMPROF_FORCE_REBUILD=k: the k-th update() of this process (the first builds) is a rebuild.
sub('src/voronoi_construct/voronoi_mesh.hpp',
    '        if (!built() || static_cast<int>(x.extent(0)) != n_) return rebuild(x, timings);\n        Report report;\n',
    '''        if (!built() || static_cast<int>(x.extent(0)) != n_) return rebuild(x, timings);
        static const char* force = std::getenv("MEMPROF_FORCE_REBUILD");
        static int update_number = 1;
        if (force && ++update_number == std::atoi(force)) return rebuild(x, timings);
        Report report;
''')
if (tree / 'src/test/distortion_test.cpp').exists():
    sub('src/test/distortion_test.cpp', '    DeviceBytes::start();\n',
        '    if (!std::getenv("KOKKOS_TOOLS_LIBS")) DeviceBytes::start();  // the callbacks would replace the tool\'s\n')
