// Random cases of voronoi::Mesh against the independent oracle (TESTING.md).
//
//   mesh_fuzz_test                      a few seconds of fixed seeds and the saved cases
//   mesh_fuzz_test smoke [--cases=DIR] [--seconds=S] [--known]   the same, as ctest calls it
//   mesh_fuzz_test run --first=S --count=N --results=FILE [--seconds=S] [--timeout=S] [--stride=K]
//                                       a long run: resumes from its results file, one
//                                       line per seed, survives crashes and hangs
//   mesh_fuzz_test one SEED [--dump=FILE]    one seed, verbose; FILE gets its Script
//   mesh_fuzz_test case FILE            a saved Script, verbose
//   mesh_fuzz_test min SEED|FILE --out=FILE [--timeout=S]   delta debugging, keeping the signature
//
// One seed is one whole case: positions, box, the Mesh type, every call. Each case ends as
//   exact     every call gave the exact mesh, or a refusal of input that has none
//   refused   a refusal naming a cause the input really has
//   valid     a refusal of input that has a mesh, or with no clear cause: a finding, a lesser one
//   bits      the mesh is right, a promise about its bits is not kept
//   rough     topology right, geometry beyond rounding but by small amounts
//   WRONG     no error, and something in the mesh is wrong
//   CRASH     the process died            HANG  no answer within the timeout

#include "check.hpp"
#include "mesh_check.hpp"
#include "mesh_fuzz.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cinttypes>
#include <cstring>
#include <dirent.h>
#include <iostream>
#include <set>

extern "C" void __gcov_dump() __attribute__((weak));  // in a coverage build

namespace {

using namespace mesh_fuzz;
using support::Exec;
using support::Memory;
using support::Positions;

enum Class { exact, refused, valid, bits, rough, wrong, crash, hang, classes };
const char* const class_name[classes] = {"exact", "refused", "valid", "bits", "rough", "WRONG", "CRASH", "HANG"};

struct Outcome {
    int kind = exact;
    std::string signature = "exact", detail;
    int op = -1;
    long long calls = 0, exact_calls = 0, refusals = 0, flips = 0, stuck = 0, host = 0, rebuilt = 0;
    std::uint64_t hash = 14695981039346656037ULL;  // over tetrahedra, faces and bits of what the calls gave
    void hit(int k, const std::string& sig, const std::string& text, int at) {
        if (k <= kind) return;
        kind = k;
        signature = std::string(class_name[k]) + ":" + sig;
        detail = text;
        op = at;
    }
};

// Long doubles of the volume and centroid checks: errors in units of the
// cell's own size, above what position rounding gives (mesh_check::Result).
constexpr double centroid_floor = 1e-6;

void mix(std::uint64_t& h, const void* data, std::size_t size) {
    const auto* b = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) h = (h ^ b[i]) * 1099511628211ULL;
}

// Positions of a call as a view for the mesh's memory.
Positions device(const Points& x) { return support::to_device(x); }

std::string category(const std::string& what) {
    auto has = [&](const char* s) { return what.find(s) != std::string::npos; };
    if (has("no particles")) return "no_particles";
    if (has("one position of the snapping grid")) return "coincident";
    if (has("reach too far")) return "reach";
    if (has("need more than")) return "overflow";
    if (has("not exact")) return "not_exact";
    if (has("too elongated")) return "elongated";
    if (has("Allocation") || has("bad_alloc") || has("allocation")) return "memory";
    return "unknown";
}

// The snap of the mesh against long double arithmetic of its own.
template <class M>
void check_snap(const M& mesh, const Points& x, Outcome& out, int at) {
    const auto p = support::to_host(mesh.positions());
    const auto& box = mesh.sides();
    long long bad = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(x[i][a]) || std::abs(x[i][a]) > 1e15 * box.side[a]) continue;
            const long double side = (long double)(box.period[a]) * box.step;
            long double y = (long double)x[i][a];
            y -= side * floorl(y / side);
            const long double k = y / box.step;
            const long double got = (long double)p(i, a) / box.step;
            long double d = fabsl(k - got - 0.5L);  // the grid step that holds x: within half of a step of it
            d = std::min(d, fabsl(d - (long double)box.period[a]));
            bad += d > 1.5L;
        }
    if (bad > 0) out.hit(wrong, "snap", std::to_string(bad) + " coordinates away from their grid step", at);
}

// Face data no check of mesh_check reads: order of each pair, faces against
// the separation, duplicates of a pair, each centroid on its bisector, float rows.
template <class M>
void check_faces(const M& mesh, const voronoi::Report& report, Outcome& out, int at) {
    const auto owner = support::to_host(mesh.owner());
    const auto neighbour = support::to_host(mesh.neighbour());
    const auto area = support::face_areas(mesh);
    const auto centroid = support::to_host(mesh.face_centroid());
    const auto g = mesh_check::grid_of(mesh);
    const int faces = mesh.faces(), n = mesh.particles();
    if (report.faces != faces) out.hit(wrong, "report_faces", std::to_string(report.faces) + " of " + std::to_string(faces), at);
    if (static_cast<int>(owner.extent(0)) != faces) out.hit(wrong, "owner_extent", "", at);
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(faces);
    long long order = 0, direction = 0, bisector = 0, range = 0;
    double worst = 0;
    for (int f = 0; f < faces; ++f) {
        const int a = owner(f), b = neighbour(f);
        if (a < 0 || b >= n || a >= n || b < 0) {
            ++range;
            continue;
        }
        order += a >= b;
        pairs.push_back({a, b});
        const auto d = oracle::difference(g, a, b);
        double along = 0, size = 0, offset = 0, d2 = 0;
        for (int k = 0; k < 3; ++k) {
            const double dk = double(d[k]) * g.step;
            along += area(f, k) * dk;
            size += area(f, k) * area(f, k);
            offset += centroid(f, k) * dk;
            d2 += dk * dk;
        }
        size = std::sqrt(size);
        if (size == 0) continue;  // a zero-area face has no direction
        if (along < -1e-9 * size * std::sqrt(d2)) ++direction;
        // On the bisector: c.d = |d|^2 / 2. Only faces of real size: a rounding-level
        // polygon has a centroid of rounding quality.
        const double spacing = std::sqrt(d2);
        if (size > 1e-12 * spacing * spacing) {
            const double e = std::abs(offset / spacing - spacing / 2) / g.step;  // grid steps
            worst = std::max(worst, e);
            bisector += e > 1;
        }
    }
    std::sort(pairs.begin(), pairs.end());
    const long long repeated = pairs.end() - std::unique(pairs.begin(), pairs.end());
    if (range > 0) out.hit(wrong, "face_range", std::to_string(range), at);
    if (order > 0) out.hit(wrong, "face_order", std::to_string(order) + " faces with owner >= neighbour", at);
    if (repeated > 0) out.hit(wrong, "face_repeated", std::to_string(repeated) + " pairs with two faces", at);
    if (direction > 0) out.hit(wrong, "face_direction", std::to_string(direction) + " faces pointing back", at);
    if (bisector > 0) out.hit(worst > 1e3 ? wrong : rough, "face_bisector", std::to_string(bisector) + " faces, worst " + std::to_string(worst) + " grid steps", at);
    if constexpr (M::float_rows) {
        auto rows = mesh.face_rows();
        const auto r = support::to_host(rows);
        long long differ = 0;
        for (int f = 0; f < faces; ++f)
            for (int k = 0; k < 3; ++k)
                differ += r(f, k) != static_cast<float>(area(f, k)) || r(f, 3 + k) != static_cast<float>(centroid(f, k));
        if (differ > 0) out.hit(wrong, "float_rows", std::to_string(differ) + " values", at);
    }
}

// Centroids of sampled cells' faces and of the cells against brute clipping.
template <class M>
void check_cell_geometry(const M& mesh, const oracle::Grid& g, int sample, Outcome& out, int at) {
    const int n = mesh.particles();
    const auto owner = support::to_host(mesh.owner());
    const auto neighbour = support::to_host(mesh.neighbour());
    const auto fc = support::to_host(mesh.face_centroid());
    const auto start = support::to_host(mesh.cell_face_start());
    const auto list = support::to_host(mesh.cell_face());
    const auto centroid = support::to_host(mesh.centroid());
    const int stride = std::max(1, n / std::max(sample, 1));
    double worst_cell = 0, worst_face = 0;
    for (int i = 0; i < n; i += stride) {
        const oracle::Cell cell = oracle::voronoi_cell(g, i);
        const long double size = cbrtl(cell.volume);
        for (int a = 0; a < 3; ++a) {
            const long double brute = cell.moment[a] / cell.volume;
            worst_cell = std::max(worst_cell, double(fabsl((long double)centroid(i, a) / g.step - brute) / size));
        }
        // Faces of one image of the neighbour, of real area, sit where brute force has them.
        for (int k = start(i); k < start(i + 1); ++k) {
            const int f = list(k), j = owner(f) == i ? neighbour(f) : owner(f);
            const auto images = cell.images.find(j);
            if (images == cell.images.end() || images->second != 1) continue;
            for (const auto& polygon : cell.faces) {
                if (polygon.neighbour != j) continue;
                const oracle::Vec a = oracle::area_vector(polygon);
                const long double area = sqrtl(oracle::dot(a, a));
                if (area < 1e-6L * size * size) continue;
                oracle::Vec m{0, 0, 0};
                for (std::size_t c = 1; c + 1 < polygon.corners.size(); ++c) {
                    const oracle::Vec t = oracle::cross(oracle::minus(polygon.corners[c], polygon.corners[0]),
                                                        oracle::minus(polygon.corners[c + 1], polygon.corners[0]));
                    const long double w = sqrtl(oracle::dot(t, t));
                    for (int d = 0; d < 3; ++d)
                        m[d] += w * (polygon.corners[0][d] + polygon.corners[c][d] + polygon.corners[c + 1][d]) / 3;
                }
                long double total = 0;
                for (std::size_t c = 1; c + 1 < polygon.corners.size(); ++c) {
                    const oracle::Vec t = oracle::cross(oracle::minus(polygon.corners[c], polygon.corners[0]),
                                                        oracle::minus(polygon.corners[c + 1], polygon.corners[0]));
                    total += sqrtl(oracle::dot(t, t));
                }
                // Stored relative to the owner, brute force relative to i.
                const oracle::Offset d = oracle::difference(g, i, j);
                for (int k2 = 0; k2 < 3; ++k2) {
                    const long double brute = m[k2] / total - (owner(f) == i ? 0.0L : (long double)d[k2]);
                    worst_face = std::max(worst_face, double(fabsl((long double)fc(f, k2) / g.step - brute) / size));
                }
            }
        }
    }
    if (worst_cell > centroid_floor) out.hit(worst_cell > 1e-3 ? wrong : rough, "cell_centroid", std::to_string(worst_cell) + " cell sizes", at);
    if (worst_face > centroid_floor) out.hit(worst_face > 1e-3 ? wrong : rough, "face_centroid", std::to_string(worst_face) + " cell sizes", at);
}

// The per-cell lists: bounds, each face in both its cells, order by the other id.
template <class M>
void check_lists(const M& mesh, Outcome& out, int at) {
    const int n = mesh.particles(), faces = mesh.faces();
    const auto start = support::to_host(mesh.cell_face_start());
    const auto list = support::to_host(mesh.cell_face());
    const auto owner = support::to_host(mesh.owner());
    const auto neighbour = support::to_host(mesh.neighbour());
    if (start(0) != 0 || start(n) != 2 * faces) {
        out.hit(wrong, "list_bounds", "start(n) " + std::to_string(start(n)) + " faces " + std::to_string(faces), at);
        return;
    }
    std::vector<int> seen(faces, 0);
    for (int i = 0; i < n; ++i) {
        if (start(i) > start(i + 1)) {
            out.hit(wrong, "list_bounds", "not monotone at " + std::to_string(i), at);
            return;
        }
        int last = -1;
        for (int k = start(i); k < start(i + 1); ++k) {
            const int f = list(k);
            if (f < 0 || f >= faces) {
                out.hit(wrong, "list_face", "face " + std::to_string(f), at);
                return;
            }
            ++seen[f];
            if (owner(f) != i && neighbour(f) != i) {
                out.hit(wrong, "list_face", "cell " + std::to_string(i) + " lists a face of others", at);
                return;
            }
            const int other = owner(f) == i ? neighbour(f) : owner(f);
            if (other <= last) {
                out.hit(wrong, "list_order", "cell " + std::to_string(i), at);
                return;
            }
            last = other;
        }
    }
    for (int f = 0; f < faces; ++f)
        if (seen[f] != 2) {
            out.hit(wrong, "list_twice", "face " + std::to_string(f) + " listed " + std::to_string(seen[f]) + " times", at);
            return;
        }
}

// Least-squares weights give back the gradient of a linear field: the fit
// is exact there, with no intercept.
template <class M>
void check_weights(const M& mesh, const oracle::Grid& g, Outcome& out, int at) {
    if constexpr (M::with_weights) {
        const int n = mesh.particles();
        const auto start = support::to_host(mesh.cell_face_start());
        const auto list = support::to_host(mesh.cell_face());
        const auto owner = support::to_host(mesh.owner());
        const auto neighbour = support::to_host(mesh.neighbour());
        const auto centroid = support::to_host(mesh.centroid());
        const auto weights = support::to_host(mesh.gradient_weights());
        const double tolerance = std::is_same_v<typename M::WeightReal, float> ? 5e-2 : 1e-6;
        const double gradient[3] = {1, -2, 3};
        long long not_finite = 0, off = 0;
        double worst = 0;
        for (int i = 0; i < n; ++i) {
            double sum[3] = {0, 0, 0};
            if (start(i + 1) - start(i) < 4) continue;  // no fit
            for (int k = start(i); k < start(i + 1); ++k) {
                const int f = list(k), j = owner(f) == i ? neighbour(f) : owner(f);
                const oracle::Offset d = oracle::difference(g, i, j);
                double du = 0;
                for (int a = 0; a < 3; ++a) du += gradient[a] * (double(d[a]) * g.step + centroid(j, a) - centroid(i, a));
                for (int a = 0; a < 3; ++a) {
                    not_finite += !std::isfinite(weights(k, a));
                    sum[a] += static_cast<double>(weights(k, a)) * du;
                }
            }
            double e = 0;
            for (int a = 0; a < 3; ++a) e = std::max(e, std::abs(sum[a] - gradient[a]));
            worst = std::max(worst, e);
            off += e > tolerance;
        }
        if (not_finite > 0) out.hit(wrong, "weights_finite", std::to_string(not_finite) + " weights", at);
        if (off > 0) out.hit(bits, "weights_fit", std::to_string(off) + " cells, worst " + std::to_string(worst), at);
    } else {
        (void)mesh;
        (void)g;
        (void)out;
        (void)at;
    }
}

// update_cells of a repaired mesh: the same bits as from a fresh build.
template <class M>
void check_cell_bits(const M& mesh, Outcome& out, int at) {
    const int n = mesh.particles();
    const auto volume = support::to_host(mesh.volume());
    const auto centroid = support::to_host(mesh.centroid());
    const auto g = mesh_check::grid_of(mesh);
    const auto& box = mesh.sides();
    Positions p("fresh", n);
    auto h = Kokkos::create_mirror_view(p);
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a) h(i, a) = (double(g.p[i][a]) + 0.5) * box.step;
    Kokkos::deep_copy(p, h);
    voronoi::Mesh<3, Exec> fresh(Exec{}, box);
    try {
        fresh.update(p);
    } catch (const std::exception&) {
        return;  // mesh_check says what a refused fresh build means
    }
    fresh.update_cells();
    const auto fv = support::to_host(fresh.volume());
    const auto fc = support::to_host(fresh.centroid());
    long long differ = 0;
    double most = 0;
    for (int i = 0; i < n; ++i) {
        differ += fv(i) != volume(i);
        most = std::max(most, std::abs(fv(i) / volume(i) - 1));
        for (int a = 0; a < 3; ++a) differ += fc(i, a) != centroid(i, a);
    }
    if (differ > 0) out.hit(bits, "fresh_cells", std::to_string(differ) + " values, volume off by " + std::to_string(most), at);
}

// Tetrahedra as a sorted set and faces by pair, volumes and centroids: what a backend must agree on.
template <class M>
void hash_mesh(const M& mesh, Outcome& out) {
    auto t = mesh_check::tets_of(mesh);
    std::vector<std::array<int, 4>> q;
    for (int i = 0; i < t.count(); ++i)
        if (t.alive[i]) {
            q.push_back(t.vertex[i]);
            std::sort(q.back().begin(), q.back().end());
        }
    std::sort(q.begin(), q.end());
    if (!q.empty()) mix(out.hash, q.data(), q.size() * sizeof(q[0]));
}

// clip(): each listed cell against brute force.
template <class M>
void check_clip(M& mesh, const Op& o, const Box& box, Outcome& out, int at, bool verbose) {
    using Slots = typename M::template View<int*>;
    Slots list("clip_list", o.list.size());
    auto h = Kokkos::create_mirror_view(list);
    for (std::size_t i = 0; i < o.list.size(); ++i) h(i) = o.list[i];
    Kokkos::deep_copy(list, h);
    const auto& cells = mesh.clip(device(o.x), list);
    const auto status = support::to_host(cells.status);
    const auto volume = support::to_host(cells.volume);
    oracle::Grid g;
    g.step = box.step;
    for (int a = 0; a < 3; ++a) g.period[a] = box.period[a];
    g.p.resize(o.x.size());
    for (std::size_t i = 0; i < o.x.size(); ++i)
        for (int a = 0; a < 3; ++a) g.p[i][a] = exact_predicates::snap(o.x[i][a], box, a);
    {  // A doubled particle has no cell, and what clip gives it means nothing.
        auto sorted = g.p;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return;
    }
    int checked = 0;
    for (const int i : o.list) {
        if (checked++ >= 8) break;
        if (status(i) != shell_voronoi::ok) continue;
        const oracle::Cell cell = oracle::voronoi_cell(g, i);
        const double brute = double(cell.volume * g.step * g.step * g.step);
        const double e = std::abs(volume(i) - brute) / brute;
        if (verbose) {
            char text[120];
            std::snprintf(text, sizeof text, "  clip cell %d status %d volume %.17g brute %.17g", i, status(i), volume(i), brute);
            std::cout << text << std::endl;
        }
        if (e * std::cbrt(double(cell.volume)) > 1e-6) out.hit(e > 1e-6 ? wrong : rough, "clip_volume", "cell " + std::to_string(i) + " off by " + sci(e), at);
    }
}

struct Limits {
    int every_call = 4096;   // n up to here is checked after every call
    int sample = 8;          // cells against brute force
    int reach_check = 1024;  // n up to here: a refusal for reach is measured against brute force
    bool verbose = false;
};

template <class M>
void run(const Script& s, Outcome& out, const Limits& limits) {
    const Box box(s.sides[0], s.sides[1], s.sides[2]);
    M mesh(Exec{}, box);
    bool timed = false, reach_measured = false;
    Points last;  // the positions the mesh is of
    auto say = [&](const std::string& text) {
        if (limits.verbose) std::cout << "  " << text << std::endl;
    };
    int at = -1;
    for (const Op& o : s.ops) {
        ++at;
        ++out.calls;
        say(std::to_string(at) + ": " + op_name(o.kind) + " " + std::to_string(o.arg) + " x=" + std::to_string(o.x.size()));
        voronoi::Report report;
        bool had_mesh = mesh.faces() > 0;
        switch (o.kind) {
            case Op::fallback:
                mesh.set_fallback(static_cast<voronoi::Fallback>(o.arg));
                continue;
            case Op::rounds:
                mesh.set_repair_rounds(o.arg);
                continue;
            case Op::timed:
                timed = true;
                continue;
            case Op::scribble: {
                if (!had_mesh) continue;
                const auto scratch = mesh.scratch(static_cast<std::size_t>(o.arg));
                const char value = static_cast<char>(0xa5);
                Kokkos::deep_copy(Exec{}, scratch, value);
                Kokkos::fence();
                continue;
            }
            case Op::clip: {
                if (static_cast<int>(o.x.size()) != mesh.particles() && mesh.particles() > 0) continue;
                try {
                    check_clip(mesh, o, box, out, at, limits.verbose);
                } catch (const std::exception& e) {
                    say(std::string("clip: ") + e.what());
                }
                continue;
            }
            case Op::cells: {
                try {
                    mesh.update_cells();
                } catch (const std::logic_error& e) {
                    if (had_mesh) out.hit(wrong, "cells_refused", e.what(), at);
                    continue;
                }
                if (!had_mesh) {
                    out.hit(wrong, "cells_no_mesh", "update_cells without a mesh did not throw", at);
                    continue;
                }
                check_lists(mesh, out, at);
                if (out.kind >= wrong) return;
                const auto g = mesh_check::grid_of(mesh);
                if (mesh.particles() <= limits.every_call) {
                    check_cell_geometry(mesh, g, limits.sample, out, at);
                    check_weights(mesh, g, out, at);
                    check_cell_bits(mesh, out, at);
                }
                if (out.kind >= wrong) return;
                continue;
            }
            default: break;
        }
        // update or rebuild.
        voronoi::Timings timings;
        try {
            const Positions x = device(o.x);
            report = o.kind == Op::rebuild ? mesh.rebuild(x, timed ? &timings : nullptr) : mesh.update(x, {}, timed ? &timings : nullptr);
            timed = false;
        } catch (const std::exception& e) {
            timed = false;
            ++out.refusals;
            const std::string what = e.what(), c = category(what);
            say(std::string(op_name(o.kind)) + " refused: " + what);
            // The input really has the cause named?
            if (c == "coincident") {
                std::vector<std::array<int, 3>> grid;
                grid.reserve(o.x.size());
                for (const Point& q : o.x) grid.push_back({exact_predicates::snap(q[0], box, 0), exact_predicates::snap(q[1], box, 1), exact_predicates::snap(q[2], box, 2)});
                std::sort(grid.begin(), grid.end());
                if (std::adjacent_find(grid.begin(), grid.end()) == grid.end()) out.hit(valid, "coincident_false", what, at);
                else out.hit(refused, c, what, at);
            } else if (c == "reach") {
                // The cause claimed: a cell of radius 3/16 of the shortest side or more.
                // Brute force over all cells, once a case, on a mesh small enough.
                const int count = static_cast<int>(o.x.size());
                double largest = -1;
                if (!reach_measured && count <= limits.reach_check && !box.cubic()) {
                    reach_measured = true;
                    oracle::Grid g;
                    g.step = box.step;
                    for (int a = 0; a < 3; ++a) g.period[a] = box.period[a];
                    g.p.resize(count);
                    for (int i = 0; i < count; ++i)
                        for (int a = 0; a < 3; ++a) g.p[i][a] = exact_predicates::snap(o.x[i][a], box, a);
                    auto sorted = g.p;
                    std::sort(sorted.begin(), sorted.end());
                    if (std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()) {
                        for (int i = 0; i < count; ++i) largest = std::max(largest, double(oracle::voronoi_cell(g, i).reach * g.step));
                        largest /= box.shortest();
                        say("largest cell radius / shortest side: " + std::to_string(largest));
                    }
                }
                if (largest >= 0 && largest < 3.0 / 16 * 0.9)
                    out.hit(valid, "reach_false", "largest radius " + sci(largest) + " of the shortest side; " + what, at);
                else
                    out.hit(refused, c, what, at);
            } else if (c == "elongated" || c == "no_particles" || c == "memory") {
                out.hit(refused, c, what, at);
            } else {
                out.hit(valid, c, what, at);
            }
            if (mesh.faces() != 0 || mesh.particles() != 0) out.hit(wrong, "after_refusal", "a refused update left a mesh", at);
            bool thrown = false;
            try {
                mesh.update_cells();
            } catch (const std::logic_error&) {
                thrown = true;
            }
            if (!thrown) out.hit(wrong, "after_refusal", "update_cells after a refusal did not throw", at);
            last.clear();
            if (out.refusals >= 3) return;  // the rest of the calls would say the same, at a build each
            continue;
        }
        out.flips += report.flips + report.host_flips;
        out.stuck += report.stuck;
        out.host += report.host_flips + report.host_rebuilds;
        out.rebuilt += report.rebuilt;
        last = o.x;
        hash_mesh(mesh, out);
        check_snap(mesh, o.x, out, at);
        check_faces(mesh, report, out, at);
        const int n = mesh.particles();
        if (n <= limits.every_call || at + 1 == static_cast<int>(s.ops.size())) {
            const auto r = mesh_check::check(mesh, limits.sample, !report.rebuilt);
            say(std::string(op_name(o.kind)) + " n=" + std::to_string(n) + " faces=" + std::to_string(mesh.faces()) +
                " flips=" + std::to_string(report.flips) + " stuck=" + std::to_string(report.stuck) +
                " host=" + std::to_string(report.host_flips + report.host_rebuilds) + " rebuilt=" + std::to_string(report.rebuilt) +
                (r.ok() ? " exact" : " NOT EXACT " + r.text()));
            if (!r.ok()) {
                if (limits.verbose) {  // for arbitration by exact arithmetic outside this program
                    const auto volume = support::to_host(mesh.volume());
                    const auto g = mesh_check::grid_of(mesh);
                    const int stride = std::max(1, n / limits.sample);
                    for (int i = 0; i < n; i += stride) {
                        char text[96];
                        std::snprintf(text, sizeof text, "cell %d volume %.17g brute %.17g", i, volume(i), double(oracle::voronoi_cell(g, i).volume * g.step * g.step * g.step));
                        say(text);
                    }
                }
                // What failed, in the order a reader would look.
                const auto& t = r.tets;
                const char* what = t.ambiguous ? "ambiguous" : t.flat ? "flat" : t.inverted ? "inverted" : t.unpaired ? "unpaired"
                                 : t.folded ? "folded" : t.wrong_adjacency ? "adjacency" : t.unused ? "unused" : t.not_empty ? "not_empty"
                                 : t.oversized ? "oversized" : !t.box_volume ? "box_volume" : r.not_finite ? "not_finite"
                                 : r.fresh_differs > 0 ? "fresh_differs" : r.brute_missing ? "brute_missing" : r.brute_extra ? "brute_extra"
                                 : r.negative ? "negative" : r.duplicates ? "duplicates" : r.closure >= 1e-11 ? "closure"
                                 : std::abs(r.total - 1) >= 1e-11 ? "total" : r.fresh_volume >= 1e-10 ? "fresh_volume" : "brute_volume";
                // Rounding-level geometry on the exact tetrahedra: not a wrong mesh.
                const bool small = t.ok() && r.not_finite == 0 && r.brute_missing == 0 && r.brute_extra == 0 && r.negative == 0 && r.fresh_differs <= 0 &&
                                   r.duplicates == 0 && r.brute_volume < 1e-6 && r.brute_area < 1e-6 && r.closure < 1e-7 && std::abs(r.total - 1) < 1e-7 && r.fresh_volume < 1e-6;
                out.hit(small ? rough : wrong, what, r.text(), at);
            }
            if (r.fresh_differs < 0) out.hit(valid, "fresh_refused", r.fresh_error, at);
        }
        if (out.kind >= wrong) return;
        ++out.exact_calls;
    }
}

void run_script(const Script& s, Outcome& out, const Limits& limits) {
    switch (s.variant) {
        case float_rows: run<voronoi::Mesh<3, Exec, float, void>>(s, out, limits); break;
        case float_weights: run<voronoi::Mesh<3, Exec, double, float>>(s, out, limits); break;
        case double_weights: run<voronoi::Mesh<3, Exec, double, double>>(s, out, limits); break;
        default: run<voronoi::Mesh<3, Exec>>(s, out, limits); break;
    }
}

// ------------------------------------------------------------------ long runs

struct Shared {
    volatile long long seed;  // the seed being run
    volatile double beat;     // when it started
};

double now_seconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void line(FILE* f, long long seed, const char* kind, const Script* s, const Outcome* o, double seconds) {
    std::fprintf(f, "%lld %s %s n=%d calls=%lld refusals=%lld flips=%lld stuck=%lld host=%lld rebuilt=%lld hash=%016" PRIx64 " t=%.3f op=%d | %s | %s\n", seed, kind,
                 o ? o->signature.c_str() : "-", s ? s->particles() : 0, o ? o->calls : 0, o ? o->refusals : 0, o ? o->flips : 0, o ? o->stuck : 0, o ? o->host : 0,
                 o ? o->rebuilt : 0, o ? o->hash : 0, seconds, o ? o->op : -1, s ? s->label.c_str() : "", o ? o->detail.substr(0, 300).c_str() : "");
    std::fflush(f);
}

// The worker: seeds from *shared on, a line for each.
void work(Shared* shared, const std::string& results, long long last, long long stride, double deadline) {
    FILE* f = std::fopen(results.c_str(), "a");
    if (!f) std::exit(3);
    const Limits limits;
    for (long long seed = shared->seed; seed <= last && now_seconds() < deadline; seed += stride) {
        shared->seed = seed;
        shared->beat = now_seconds();
        const double t0 = now_seconds();
        const Script s = make_script(static_cast<std::uint64_t>(seed));
        Outcome o;
        run_script(s, o, limits);
        line(f, seed, class_name[o.kind], &s, &o, now_seconds() - t0);
    }
    shared->seed = last + stride;
    std::fclose(f);
}

// The seed after the last one of a results file.
long long resume_seed(const std::string& results, long long first, long long stride) {
    std::ifstream in(results);
    std::string text;
    long long seed = first - stride;
    while (std::getline(in, text)) {
        char* end = nullptr;
        const long long s = std::strtoll(text.c_str(), &end, 10);
        if (end != text.c_str()) seed = std::max(seed, s);
    }
    return seed + stride;
}

int long_run(long long first, long long count, long long stride, const std::string& results, double seconds, double timeout) {
    const long long last = first + (count - 1) * stride;
    auto* shared = static_cast<Shared*>(mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    shared->seed = resume_seed(results, first, stride);
    const double deadline = now_seconds() + seconds;
    std::printf("mesh_fuzz run: seeds %lld to %lld by %lld, resuming at %lld, results %s\n", first, last, stride, static_cast<long long>(shared->seed), results.c_str());
    std::fflush(stdout);
    while (shared->seed <= last && now_seconds() < deadline) {
        shared->beat = now_seconds();
        const pid_t child = fork();
        if (child == 0) {
            prctl(PR_SET_PDEATHSIG, SIGKILL);  // no orphan past a killed job
            const rlimit none{0, 0};
            setrlimit(RLIMIT_CORE, &none);
            Kokkos::initialize();
            work(shared, results, last, stride, deadline);
            Kokkos::finalize();
            if (__gcov_dump) __gcov_dump();  // _exit skips it
            _exit(0);
        }
        int status = 0;
        const char* kind = nullptr;
        for (;;) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                if (WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0)) kind = "CRASH";
                break;
            }
            if (now_seconds() - shared->beat > timeout) {
                kill(child, SIGKILL);
                waitpid(child, &status, 0);
                kind = "HANG";
                break;
            }
            usleep(20000);
        }
        if (kind == nullptr) break;
        const long long seed = shared->seed;
        Outcome o;
        o.kind = std::strcmp(kind, "CRASH") == 0 ? crash : hang;
        o.signature = std::string(kind) + ":" + (WIFSIGNALED(status) ? "signal" + std::to_string(WTERMSIG(status)) : "exit");
        const Script s;  // the driver's memory stays small: the seed says it all
        FILE* f = std::fopen(results.c_str(), "a");
        line(f, seed, kind, &s, &o, now_seconds() - shared->beat);
        std::fclose(f);
        shared->seed = seed + stride;
    }
    return 0;
}

// ------------------------------------------------------------------- one case

std::string run_verbose(const Script& s) {
    Limits limits;
    limits.verbose = true;
    Outcome o;
    std::cout << "label " << s.label << "\nbox " << s.sides[0] << " " << s.sides[1] << " " << s.sides[2] << " variant " << s.variant
              << " n " << s.particles() << " calls " << s.ops.size() << std::endl;
    run_script(s, o, limits);
    std::cout << "outcome " << o.signature << "\ndetail " << o.detail << "\ncalls " << o.calls << " op " << o.op << std::endl;
    return o.signature;
}

// ------------------------------------------------------------------- shrinking

// The signature of a script, in a process of its own: a candidate may crash or hang.
std::string signature_in_child(const std::string& program, const Script& s, const std::string& scratch, double timeout) {
    save(s, scratch);
    int pipe_ends[2];
    if (pipe(pipe_ends) != 0) return "error";
    const pid_t child = fork();
    if (child == 0) {
        dup2(pipe_ends[1], 1);
        const int null = open("/dev/null", O_WRONLY);
        dup2(null, 2);
        close(pipe_ends[0]);
        const rlimit none{0, 0};
        setrlimit(RLIMIT_CORE, &none);
        execl(program.c_str(), program.c_str(), "case", scratch.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pipe_ends[1]);
    fcntl(pipe_ends[0], F_SETFL, O_NONBLOCK);
    std::string output;
    const double start = now_seconds();
    int status = 0;
    bool done = false, killed = false;
    char chunk[4096];
    while (!done) {
        ssize_t got;
        while ((got = read(pipe_ends[0], chunk, sizeof chunk)) > 0) output.append(chunk, got);
        if (waitpid(child, &status, WNOHANG) == child) done = true;
        else if (now_seconds() - start > timeout) {
            kill(child, SIGKILL);
            waitpid(child, &status, 0);
            killed = done = true;
        } else usleep(2000);
    }
    ssize_t got;
    while ((got = read(pipe_ends[0], chunk, sizeof chunk)) > 0) output.append(chunk, got);
    close(pipe_ends[0]);
    if (killed) return "HANG:timeout";
    if (WIFSIGNALED(status)) return "CRASH:signal" + std::to_string(WTERMSIG(status));
    const auto at = output.rfind("outcome ");
    if (at == std::string::npos) return "CRASH:exit";
    return output.substr(at + 8, output.find('\n', at) - at - 8);
}

// Delta debugging: calls, then particles, as long as the signature stays.
Script shrink(const Script& start, const std::string& program, const std::string& scratch, const std::string& signature, double timeout) {
    Script s = start;
    int runs = 0;
    auto same = [&](const Script& candidate) {
        ++runs;
        return signature_in_child(program, candidate, scratch, timeout) == signature;
    };
    auto drop_calls = [&]() {
        bool any = false;
        for (std::size_t width = std::max<std::size_t>(s.ops.size() / 2, 1); width >= 1; width /= 2) {
            for (std::size_t first = 0; first + width <= s.ops.size();) {
                Script c = s;
                c.ops.erase(c.ops.begin() + first, c.ops.begin() + first + width);
                if (!c.ops.empty() && same(c)) {
                    s = std::move(c);
                    any = true;
                } else {
                    first += width;
                }
            }
            if (width == 1) break;
        }
        return any;
    };
    auto drop_particles = [&]() {
        bool any = false;
        int n = s.particles();
        for (int width = std::max(n / 2, 1); width >= 1; width /= 2) {
            for (int first = 0; first < n;) {
                std::vector<char> drop(n, 0);
                for (int i = first; i < std::min(n, first + width); ++i) drop[i] = 1;
                Script c = without_particles(s, drop);
                if (c.particles() > 0 && same(c)) {
                    s = std::move(c);
                    n = s.particles();
                    any = true;
                } else {
                    first += width;
                }
            }
            if (width == 1) break;
            width = std::min(width, std::max(n, 2));
        }
        return any;
    };
    for (int pass = 0; pass < 6; ++pass) {
        const bool a = drop_calls(), b = drop_particles();
        std::cout << "pass " << pass << ": n " << s.particles() << " calls " << s.ops.size() << " after " << runs << " runs" << std::endl;
        if (!a && !b) break;
    }
    return s;
}

// --------------------------------------------------------------------- ctest

std::string header_of(const std::string& path) {
    std::ifstream in(path);
    std::string text, known;
    while (std::getline(in, text) && text.rfind("ops ", 0) != 0)
        if (text.rfind("known ", 0) == 0) known = text.substr(6);
    return known;
}

void smoke(Check& c, const std::string& directory, double seconds, bool with_known) {
    std::vector<std::string> names;
    if (DIR* d = opendir(directory.c_str())) {
        while (dirent* e = readdir(d)) {
            const std::string name = e->d_name;
            if (name.size() > 5 && name.substr(name.size() - 5) == ".case") names.push_back(name);
        }
        closedir(d);
    }
    std::sort(names.begin(), names.end());
    for (const std::string& name : names) {
        const std::string path = directory + "/" + name, known = header_of(path);
        if (!known.empty() && !with_known) {
            std::cout << "skipped, known: " << name << " " << known << std::endl;
            continue;
        }
        Outcome o;
        run_script(load(path), o, Limits{});
        c.expect(o.kind <= valid, "case " + name + " " + o.signature + " " + o.detail);
    }
    const double start = now_seconds();
    long long cases = 0, count[classes] = {};
    for (long long seed = 1; now_seconds() - start < seconds; ++seed) {
        const Script s = make_script(static_cast<std::uint64_t>(seed));
        Outcome o;
        Limits limits;
        limits.every_call = 2048;
        run_script(s, o, limits);
        ++cases;
        ++count[o.kind];
        c.expect(o.kind != wrong, "seed " + std::to_string(seed) + " " + o.signature + " " + o.detail);
    }
    std::cout << cases << " seeds:";
    for (int k = 0; k < classes; ++k) std::cout << " " << class_name[k] << "=" << count[k];
    std::cout << std::endl;
}

std::string option(int argc, char** argv, const std::string& name, const std::string& otherwise) {
    const std::string key = "--" + name + "=";
    for (int i = 1; i < argc; ++i)
        if (std::strncmp(argv[i], key.c_str(), key.size()) == 0) return argv[i] + key.size();
    return otherwise;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 && argv[1][0] != '-' ? argv[1] : "smoke";
    const double timeout = std::stod(option(argc, argv, "timeout", "300"));
    if (mode == "run") {
        const std::string results = option(argc, argv, "results", "");
        if (results.empty()) {
            std::cerr << "run needs --results=FILE" << std::endl;
            return 2;
        }
        return long_run(std::stoll(option(argc, argv, "first", "1")), std::stoll(option(argc, argv, "count", "1000")),
                        std::stoll(option(argc, argv, "stride", "1")), results, std::stod(option(argc, argv, "seconds", "1e9")), timeout);
    }
    if (mode == "min") {  // a process per candidate, no Kokkos here
        const std::string what = argc > 2 ? argv[2] : "";
        const std::string out = option(argc, argv, "out", "minimal.case");
        char self[4096];
        const ssize_t length = readlink("/proc/self/exe", self, sizeof self - 1);
        if (length <= 0) return 2;
        self[length] = 0;
        Script s = what.find_first_not_of("0123456789") == std::string::npos ? make_script(std::stoull(what)) : load(what);
        const std::string scratch = out + ".try";
        const std::string signature = signature_in_child(self, s, scratch, timeout);
        std::cout << "seed or file " << what << ": " << signature << std::endl;
        if (signature == "exact" || signature.rfind("refused", 0) == 0) return 0;
        s = shrink(s, self, scratch, signature, timeout);
        s.label += " (min of " + what + ", " + signature + ")";
        save(s, out);
        std::remove(scratch.c_str());
        std::cout << "minimal: n " << s.particles() << " calls " << s.ops.size() << " " << signature << " -> " << out << std::endl;
        return 0;
    }
    Kokkos::ScopeGuard guard;
    if (mode == "one" || mode == "case") {
        if (argc < 3) return 2;
        const Script s = mode == "one" ? make_script(std::stoull(argv[2])) : load(argv[2]);
        const std::string dump = option(argc, argv, "dump", "");
        if (!dump.empty()) save(s, dump);
        run_verbose(s);
        return 0;
    }
    Check c;
    smoke(c, option(argc, argv, "cases", "fuzz_cases"), std::stod(option(argc, argv, "seconds", "5")), option(argc, argv, "known", "") == "1");
    std::cout << (c.failed() ? "FAILED\n" : "passed\n");
    return c.failed() != 0;
}
