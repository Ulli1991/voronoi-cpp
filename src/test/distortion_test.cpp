// Mesh under flows that distort it (distortion.hpp): prescribed velocities, no hydro, then with a drift to the
// centroids.

#include "check.hpp"
#include "distortion.hpp"

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    using namespace distortion;
    DeviceBytes::start();
    Check check;
    std::vector<std::string> flows;
    Options base;
    base.n = 1000;
    base.steps = 80;
    base.oracle_every = 40;
    base.oracle_cells = 4;
    base.print = false;
    std::vector<double> drifts{0};
    bool fast_lattice = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--steps=", 0) == 0) base.steps = std::stoi(a.substr(8));
        else if (a.rfind("--n=", 0) == 0) base.n = std::stoi(a.substr(4));
        else if (a.rfind("--d=", 0) == 0) base.displacement = std::stod(a.substr(4));
        else if (a.rfind("--every=", 0) == 0) base.oracle_every = std::stoi(a.substr(8));
        else if (a.rfind("--rebuild-every=", 0) == 0) base.rebuild_every = std::stoi(a.substr(16));
        else if (a.rfind("--cells=", 0) == 0) base.oracle_cells = std::stoi(a.substr(8));
        else if (a.rfind("--drift=", 0) == 0) drifts = {std::stod(a.substr(8))};
        else if (a.rfind("--seconds=", 0) == 0) base.seconds = std::stod(a.substr(10));
        else if (a.rfind("--shape-every=", 0) == 0) base.shape_every = std::stoi(a.substr(14));
        else if (a == "--final-oracle") base.final_oracle = true;
        else if (a == "--print") base.print = true;
        else if (a == "--dump") base.dump = true;
        else if (a == "--fallback=host") base.fallback = voronoi::Fallback::host;
        else if (a == "--fallback=rebuild") base.fallback = voronoi::Fallback::rebuild;
        else if (a == "--no-drift") drifts = {0};
        else if (a == "--fast-lattice") fast_lattice = true;
        else flows.push_back(a);
    }
    const bool defaults = flows.empty();
    if (defaults || fast_lattice) {
        // Exact 8x8x8 cubic lattice check for shape_of(): circumradius R = (sqrt(3)/2) * spacing, so aspect = sqrt(3)
        // and reach = sqrt(3) * spacing (catches reading non-existent column 3 of Points3 centre).
        constexpr int m = 8, nl = m * m * m;
        constexpr double h = 1.0 / m;
        tet_mesh::Points4<Memory> xl("lattice_x", nl);
        auto hxl = Kokkos::create_mirror_view(xl);
        for (int iz = 0; iz < m; ++iz)
            for (int iy = 0; iy < m; ++iy)
                for (int ix = 0; ix < m; ++ix) {
                    const int id = (iz * m + iy) * m + ix;
                    hxl(id, 0) = (ix + 0.5) * h;
                    hxl(id, 1) = (iy + 0.5) * h;
                    hxl(id, 2) = (iz + 0.5) * h;
                    hxl(id, 3) = 0;
                }
        Kokkos::deep_copy(xl, hxl);
        voronoi::Mesh<3, Exec> lmesh(Exec{}, 1.0);
        lmesh.rebuild(xl);
        lmesh.update_cells();
        const distortion::Shape lshape = shape_of(lmesh, h);
        const double rt3 = std::sqrt(3.0);
        check.expect(std::abs(lshape.aspect - rt3) < 1e-11 && std::abs(lshape.reach - rt3 * h) < 1e-11 &&
                         std::abs(lshape.smallest_gap - 1.0) < 1e-11,
                     "8^3 cubic lattice shape_of: aspect=" + sci(lshape.aspect) + " reach=" + sci(lshape.reach) +
                         " gap=" + sci(lshape.smallest_gap));
        // Coplanar sliver tetrahedron fallback check for tet_mesh::circumradius2 (exercises exact i128 det != 0 branch):
        const int sliver_corners[4] = {0, 1, m, m + 1};  // 4 corners of a flat square in z = 0.5*h -> det == 0 fallback
        const int wedge_corners[4] = {0, 1, m, m * m};   // right-angled corner of cube of side h -> R^2 = 3/4 h^2
        const double r2_wedge = tet_mesh::circumradius2(lmesh.positions(), lmesh.sides(), wedge_corners);
        // Nearly coplanar sliver (1 grid step out of plane, rounded_sliver triggers exact i128 circumcentre det != 0):
        auto hxs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, lmesh.positions());
        hxs(m + 1, 2) += lmesh.sides().step;
        tet_mesh::Points4<Memory> xs("sliver_x", nl);
        Kokkos::deep_copy(xs, hxs);
        const double r2_sliver = tet_mesh::circumradius2(xs, lmesh.sides(), sliver_corners);
        // Exact analytical circumradius of {(0,0,0), (h,0,0), (0,h,0), (h,h,s)} with s = box.step:
        // R^2 = (h^2 + (s/2)^2) ... actually vertex (h,h,s) has cx = h/2, cy = h/2, and cz satisfies
        // (h/2)^2 + (h/2)^2 + cz^2 = (h/2)^2 + (h/2)^2 + (s - cz)^2 => cz = s/2!!
        // Wait: (0,0,0), (h,0,0), (0,h,0) lie on circle of radius h/sqrt(2) around (h/2, h/2, 0), AND (h,h,0) ALSO lies
        // on THAT SAME CIRCLE! Moving (h,h,0) to (h,h,s) only shifts cz from 0 to s/2, so R^2 = h^2/2 + s^2/4!
        // Instead, take 3 collinear-like points {(0,0,0), (h,0,0), (2*h, s, 0), (0, 0, h)} where det != 0 gives R >> h!
        const int obtuse_sliver[4] = {0, 1, 2, m * m};  // (0,0,0), (h,0,0), (2h,0,0)+1 step in y, (0,0,h)
        hxs(2, 1) += lmesh.sides().step;
        Kokkos::deep_copy(xs, hxs);
        const double r2_obtuse_sliver = tet_mesh::circumradius2(xs, lmesh.sides(), obtuse_sliver);
        // Non-orthogonal sliver where FP64 rounded_circumcentre cancels in det (`volume6 == 0.0 -> inf/nan`) while
        // exact i128 det != 0 gives exact finite circumradius:
        // d1 = (2^27, 2^27 + 1, 0), d2 = (2^27 - 1, 2^27, 0), d3 = (2^26, 2^26, 1) -> d1 x d2 = (0, 0, 1),
        // volume6_exact = 1 != 0, whereas R::cross(d1, d2).z = (2^27 * 2^27) - (2^27+1)*(2^27-1) cancels in FP64
        // when scaled by larger integer factors (e.g. (300000000, 300000001, 0) and (299999999, 300000000, 0)):
        // 300000000^2 = 9e16 > 2^53 = 9.007e15, so FP64 rounds (3e8+1)*(3e8-1) = 9e16 - 1 to 9e16 -> volume6 == 0!
        const double st = lmesh.sides().step;
        hxs(0, 0) = 0;                 hxs(0, 1) = 0;                 hxs(0, 2) = 0;
        hxs(1, 0) = 200000000.0 * st;  hxs(1, 1) = 200000001.0 * st;  hxs(1, 2) = 0;
        hxs(2, 0) = 199999999.0 * st;  hxs(2, 1) = 200000000.0 * st;  hxs(2, 2) = 0;
        hxs(3, 0) = 0;                 hxs(3, 1) = 0;                 hxs(3, 2) = 100000000.0 * st;
        Kokkos::deep_copy(xs, hxs);
        const int cancel_sliver[4] = {0, 1, 2, 3};
        const double r2_cancel_sliver = tet_mesh::circumradius2(xs, lmesh.sides(), cancel_sliver);
        check.expect(std::abs(r2_wedge - 0.75 * h * h) < 1e-14 && std::abs(r2_sliver - 0.5 * h * h) < 1e-12 &&
                         std::isfinite(r2_obtuse_sliver) && r2_obtuse_sliver > 1e5 &&
                         std::isfinite(r2_cancel_sliver) && r2_cancel_sliver > 0.0,
                     "tet_mesh::circumradius2 exact right-wedge & i128 cancellation-sliver fallback");
    }
    if (fast_lattice) return check.failed() != 0;
    if (defaults) flows = all_flows();
    for (const auto& flow : flows)
        for (const double drift : drifts) {
            Options o = base;
            o.flow = flow;
            o.drift = drift;
            Kokkos::Timer timer;
            const Summary s = run(o);
            check.expect(s.wrong_step < 0 && std::isfinite(s.aspect) && s.aspect > 1.0 && s.aspect < 1e11 &&
                             std::isfinite(s.reach) && s.reach > 0.0 && s.reach < 2.0,
                         text(o, s) + " [" + sci(timer.seconds()) + " s]");
        }
    if (defaults)  // the drift of this driver, on three flows
        for (const std::string flow : {"shear", "turbulence", "thin"}) {
            Options o = base;
            o.flow = flow;
            o.drift = 0.1;
            const Summary s = run(o);
            check.expect(s.wrong_step < 0, text(o, s));
        }
    return check.failed() != 0;
}
