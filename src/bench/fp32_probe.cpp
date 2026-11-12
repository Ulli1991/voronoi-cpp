// Probe, not a test: errors of float geometry against the double mesh. Usage: fp32_probe <n> <kind> <box side> [steps]
// Builds Mesh<3, Exec, float> (double arrays and float rows), optionally moves it `steps` bench-flow steps of 0.1 spacings,
// then recomputes face geometry on the host in several precision variants and compares each with the device's double.

#include "support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace support;
using V3 = std::array<double, 3>;

V3 sub(V3 a, V3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(V3 a, V3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double norm(V3 a) { return std::sqrt(dot(a, a)); }
using F3 = std::array<float, 3>;
F3 fsub(F3 a, F3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
F3 fcross(F3 a, F3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
float fdot(F3 a, F3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// Median, 99th percentile and maximum of v (copied).
std::array<double, 3> stats(std::vector<double> v) {
    if (v.empty()) return {0, 0, 0};
    auto at = [&](double q) {
        const std::size_t k = std::min(v.size() - 1, static_cast<std::size_t>(q * (v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + k, v.end());
        return v[k];
    };
    const double m = at(0.5), p = at(0.99);
    return {m, p, *std::max_element(v.begin(), v.end())};
}
void print(const char* variant, const char* what, const std::vector<double>& v) {
    const auto s = stats(v);
    std::printf("err: variant=%s quantity=%s median=%.3e p99=%.3e max=%.3e\n", variant, what, s[0], s[1], s[2]);
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const int requested = std::stoi(argv[1]);
    const std::string kind = argv[2];
    const double side = std::stod(argv[3]);
    const int steps = argc > 4 ? std::stoi(argv[4]) : 0;
    const Box box(side);
    Points points = in_slot_order(make_points(kind, requested, box), box);
    const int n = static_cast<int>(points.size());
    const double h = side * std::cbrt(1.0 / n);
    voronoi::Mesh<3, Exec, float> mesh(Exec(), box);
    mesh.update(to_device(points));
    const Flow flow;
    for (int s = 0; s < steps; ++s) {
        flow.advect(points, 0.1 * h, box);
        mesh.update(to_device(points));
    }
    mesh.update_cells();
    const auto& t = mesh.tetrahedra();
    const auto x = to_host(mesh.positions());
    const auto centre = to_host(t.centre);
    const auto vert = to_host(t.vertex);
    const auto owner = to_host(t.owner), neighbour = to_host(t.neighbour);
    const auto ring_start = to_host(t.ring_start), ring_length = to_host(t.ring_length), ring = to_host(t.ring);
    const auto area = to_host(mesh.area()), fcen = to_host(mesh.face_centroid());
    const auto rows = to_host(mesh.face_rows());
    const auto volume = to_host(mesh.volume());
    const auto ccen = to_host(mesh.centroid());
    const int faces = mesh.faces();
    const double step = box.step, per_step = box.per_step, period = static_cast<double>(box.period[0]);
    std::printf("# n=%d kind=%s side=%g steps=%d faces=%d spacing=%g\n", n, kind.c_str(), side, steps, faces, h);

    auto k_of = [&](int i, int a) { return std::nearbyint(x(i, a) * per_step); };
    auto wrap = [&](double e) { return e > 0.5 * period ? e - period : e < -0.5 * period ? e + period : e; };
    auto dpos = [&](int i, int j) {  // x_j - x_i, nearest image
        V3 d;
        for (int a = 0; a < 3; ++a) d[a] = wrap(k_of(j, a) - k_of(i, a)) * step;
        return d;
    };
    // Centre variants in grid steps: exact (as stored), float absolute, float relative to the tetrahedron's corner 0.
    enum { exact, float_absolute, float_relative, float_computed };
    // float_computed: the circumcentre from the corner offsets in float arithmetic (no sliver fallback), in grid steps.
    std::vector<std::array<double, 3>> computed(centre.extent(0));
    for (int tet = 0; tet < static_cast<int>(centre.extent(0)); ++tet) {
        const int v0 = vert(tet, 0);
        if (v0 < 0 || vert(tet, 1) < 0 || vert(tet, 2) < 0 || vert(tet, 3) < 0) continue;
        F3 d[3];
        for (int k = 0; k < 3; ++k) {
            const V3 e = dpos(v0, vert(tet, k + 1));
            d[k] = F3{float(e[0] * per_step), float(e[1] * per_step), float(e[2] * per_step)};
        }
        const F3 bc = fcross(d[1], d[2]), ca = fcross(d[2], d[0]), ab = fcross(d[0], d[1]);
        const float den = 2 * fdot(d[0], bc), a2 = fdot(d[0], d[0]), b2 = fdot(d[1], d[1]), c2 = fdot(d[2], d[2]);
        for (int a = 0; a < 3; ++a)
            computed[tet][a] = k_of(v0, a) + double((a2 * bc[a] + b2 * ca[a] + c2 * ab[a]) / den);
    }
    auto centre_of = [&](int tet, int a, int how) {
        const double c = centre(tet, a);
        if (how == exact) return c;
        if (how == float_computed) return computed[tet][a];
        if (how == float_absolute) return static_cast<double>(static_cast<float>(c));
        const double k = k_of(vert(tet, 0), a);
        return k + static_cast<double>(static_cast<float>(wrap(c - k)));
    };
    struct Faces {
        std::vector<V3> area, centroid;
    };
    // Face geometry as tet_mesh::faces does it; in_float: vertices rounded to float relative to the owner, all in float.
    auto compute = [&](int how, bool in_float) {
        Faces out{std::vector<V3>(faces), std::vector<V3>(faces)};
        for (int f = 0; f < faces; ++f) {
            const int i = owner(f), j = neighbour(f), b = ring_start(f), e = b + ring_length(f);
            auto vtx = [&](int m) {
                V3 v;
                for (int a = 0; a < 3; ++a) v[a] = wrap(centre_of(ring(m), a, how) - k_of(i, a)) * step;
                return v;
            };
            const V3 dj = dpos(i, j);
            V3 A, C;
            if (!in_float) {
                const V3 first = vtx(b);
                V3 prev = vtx(b + 1), twice{0, 0, 0}, weighted{0, 0, 0};
                double weight = 0;
                for (int m = b + 2; m < e; ++m) {
                    const V3 v = vtx(m), tw = cross(sub(prev, first), sub(v, first));
                    const double w = std::abs(dot(tw, dj));
                    for (int a = 0; a < 3; ++a) {
                        twice[a] += tw[a];
                        weighted[a] += (prev[a] + v[a]) * w;
                    }
                    weight += w;
                    prev = v;
                }
                for (int a = 0; a < 3; ++a) {
                    A[a] = 0.5 * twice[a];
                    C[a] = weight > 0 ? (first[a] + weighted[a] / weight) / 3 : first[a];
                }
            } else {
                auto fv = [&](int m) {
                    const V3 v = vtx(m);
                    return F3{float(v[0]), float(v[1]), float(v[2])};
                };
                const F3 d{float(dj[0]), float(dj[1]), float(dj[2])};
                const F3 first = fv(b);
                F3 prev = fv(b + 1), twice{0, 0, 0}, weighted{0, 0, 0};
                float weight = 0;
                for (int m = b + 2; m < e; ++m) {
                    const F3 v = fv(m), tw = fcross(fsub(prev, first), fsub(v, first));
                    const float w = std::abs(fdot(tw, d));
                    for (int a = 0; a < 3; ++a) {
                        twice[a] += tw[a];
                        weighted[a] += (prev[a] + v[a]) * w;
                    }
                    weight += w;
                    prev = v;
                }
                for (int a = 0; a < 3; ++a) {
                    A[a] = 0.5f * twice[a];
                    C[a] = weight > 0 ? (first[a] + weighted[a] / weight) / 3.0f : first[a];
                }
            }
            if (dot(A, dj) < 0)
                for (int a = 0; a < 3; ++a) A[a] = -A[a];
            out.area[f] = A;
            out.centroid[f] = C;
        }
        return out;
    };
    // Compares a set of faces with the device double: faces, then cells (volume, centroid, closure) summed from them.
    auto compare = [&](const char* name, const Faces& g) {
        std::vector<double> rel_area, area_h2, cen_h, vol_rel, ccen_h, closure, far_area, near_area;
        std::vector<double> vol(n, 0.0);
        std::vector<V3> mom(n, V3{0, 0, 0}), sum(n, V3{0, 0, 0});
        std::vector<double> abs_sum(n, 0.0);
        for (int f = 0; f < faces; ++f) {
            const V3 a0{area(f, 0), area(f, 1), area(f, 2)}, c0{fcen(f, 0), fcen(f, 1), fcen(f, 2)};
            const double e = norm(sub(g.area[f], a0)), m = norm(a0);
            if (m > 0) rel_area.push_back(e / m);
            area_h2.push_back(e / (h * h));
            cen_h.push_back(norm(sub(g.centroid[f], c0)) / h);
            const int i = owner(f), j = neighbour(f);
            double far = 0;
            for (int a = 0; a < 3; ++a) far = std::max(far, x(i, a) / side);
            if (m > 0 && far > 0.75) far_area.push_back(e / m);
            if (m > 0 && far < 0.25) near_area.push_back(e / m);
            const V3 dj = dpos(i, j);
            const double pyr = std::abs(dot(g.area[f], dj)) / 6;
            for (int a = 0; a < 3; ++a) {
                // pyramid centroid at 3/4 from the generator to the face centroid; relative to i, then to j
                mom[i][a] += pyr * 0.75 * g.centroid[f][a];
                mom[j][a] += pyr * 0.75 * (g.centroid[f][a] - dj[a]);
                sum[i][a] += g.area[f][a];
                sum[j][a] -= g.area[f][a];
            }
            vol[i] += pyr;
            vol[j] += pyr;
            abs_sum[i] += norm(g.area[f]);
            abs_sum[j] += norm(g.area[f]);
        }
        long double total = 0;
        for (int i = 0; i < n; ++i) {
            total += vol[i];
            vol_rel.push_back(std::abs(vol[i] - volume(i)) / volume(i));
            V3 c;
            for (int a = 0; a < 3; ++a) c[a] = mom[i][a] / vol[i] - ccen(i, a);
            ccen_h.push_back(norm(c) / h);
            closure.push_back(norm(sum[i]) / abs_sum[i]);
        }
        print(name, "face_area_rel", rel_area);
        print(name, "face_area_over_h2", area_h2);
        print(name, "face_centroid_over_h", cen_h);
        print(name, "face_area_rel_near_origin", near_area);
        print(name, "face_area_rel_far_corner", far_area);
        print(name, "cell_volume_rel", vol_rel);
        print(name, "cell_centroid_over_h", ccen_h);
        print(name, "cell_closure", closure);
        std::printf("err: variant=%s quantity=volume_sum_minus_box_rel value=%.3e\n", name,
                    static_cast<double>((total - box.volume()) / box.volume()));
    };
    {  // the device double itself: closure and volume sum of the stored arrays
        Faces d{std::vector<V3>(faces), std::vector<V3>(faces)};
        for (int f = 0; f < faces; ++f) {
            d.area[f] = {area(f, 0), area(f, 1), area(f, 2)};
            d.centroid[f] = {fcen(f, 0), fcen(f, 1), fcen(f, 2)};
        }
        compare("device_double", d);
        Faces r = d;
        for (int f = 0; f < faces; ++f)
            for (int a = 0; a < 3; ++a) {
                r.area[f][a] = rows(f, a);
                r.centroid[f][a] = rows(f, 3 + a);
            }
        compare("float_rows", r);
    }
    compare("host_double", compute(exact, false));
    compare("centre_float_absolute", compute(float_absolute, false));
    compare("centre_float_relative", compute(float_relative, false));
    compare("faces_in_float", compute(exact, true));
    compare("centre_relative_faces_in_float", compute(float_relative, true));
    compare("centre_computed_float", compute(float_computed, false));
    {  // cell volume and centroid (relative to the generator) rounded to float, as stored
        std::vector<double> v, c;
        for (int i = 0; i < n; ++i) {
            v.push_back(std::abs(double(float(volume(i))) - volume(i)) / volume(i));
            V3 d;
            for (int a = 0; a < 3; ++a) d[a] = double(float(ccen(i, a))) - ccen(i, a);
            c.push_back(norm(d) / h);
        }
        print("cell_stored_float", "cell_volume_rel", v);
        print("cell_stored_float", "cell_centroid_over_h", c);
    }
    {  // circumcentre position error itself, in spacings
        std::vector<double> ea, er, ec;
        std::vector<char> used(centre.extent(0), 0);
        for (int f = 0; f < faces; ++f)
            for (int m = ring_start(f); m < ring_start(f) + ring_length(f); ++m) used[ring(m)] = 1;
        for (int s = 0; s < static_cast<int>(used.size()); ++s) {
            if (!used[s]) continue;
            V3 da, dr, dc;
            for (int a = 0; a < 3; ++a) {
                da[a] = wrap(centre_of(s, a, float_absolute) - centre(s, a)) * step;
                dr[a] = wrap(centre_of(s, a, float_relative) - centre(s, a)) * step;
                dc[a] = wrap(centre_of(s, a, float_computed) - centre(s, a)) * step;
            }
            ea.push_back(norm(da) / h);
            er.push_back(norm(dr) / h);
            ec.push_back(norm(dc) / h);
        }
        print("centre_computed_float", "circumcentre_over_h", ec);
        long long off = 0;
        for (double e : ec) off += e > 1e-3;
        std::printf("err: variant=centre_computed_float quantity=circumcentres_off_by_1e-3h value=%lld of %zu\n", off, ec.size());
        print("centre_float_absolute", "circumcentre_over_h", ea);
        print("centre_float_relative", "circumcentre_over_h", er);
    }
    return 0;
}
