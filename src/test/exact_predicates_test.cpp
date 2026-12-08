// Exact predicates: orientation and in-sphere signs equal an independent integer evaluation, near-degenerate and large
// inputs included; ties are broken consistently; periodic offsets take the nearest image.
// Exercises exact_predicates (orient, in_sphere, snap, Box) only; shares no helper header.

#include "check.hpp"
#include "exact_predicates.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>

namespace {

namespace ep = exact_predicates;
using ep::i128;
using ep::Offset;

// Reference 3x3 determinant in 128 bits. Used by: reference_in_sphere and the orientation checks.
i128 det(const Offset& a, const Offset& b, const Offset& c) {
    return i128(a[0]) * (i128(b[1]) * c[2] - i128(b[2]) * c[1]) + i128(a[1]) * (i128(b[2]) * c[0] - i128(b[0]) * c[2]) +
           i128(a[2]) * (i128(b[0]) * c[1] - i128(b[1]) * c[0]);
}

// Sign of v as -1, 0, +1; compared with ep::orient / ep::in_sphere results.
int sign(i128 v) { return v > 0 ? 1 : v < 0 ? -1 : 0; }

// Reference in-sphere for small coordinates from the circumcentre (p0 at the origin: inside iff |e|² < 2 e.C);
// returns +1 inside, -1 outside, 0 on the sphere. Used by: the in-sphere comparison against ep::in_sphere.
int reference_in_sphere(const Offset* p) {
    Offset q[4];
    for (int k = 0; k < 4; ++k) q[k] = ep::minus(p[k + 1], p[0]);
    const Offset &a = q[0], &b = q[1], &c = q[2], &e = q[3];
    const i128 d = det(a, b, c);
    auto cross = [](const Offset& u, const Offset& v, int axis) {
        const int i = (axis + 1) % 3, j = (axis + 2) % 3;
        return i128(u[i]) * v[j] - i128(u[j]) * v[i];
    };
    i128 e_dot_n = 0;
    for (int axis = 0; axis < 3; ++axis)
        e_dot_n += e[axis] * (ep::lift(a) * cross(b, c, axis) + ep::lift(b) * cross(c, a, axis) +
                              ep::lift(c) * cross(a, b, axis));
    return sign(e_dot_n - ep::lift(e) * d) * sign(d);
}

// Uniform integer offset in [-range, range]³. Used by: the random orientation and in-sphere sections.
Offset random_offset(std::mt19937_64& rng, long long range) {
    std::uniform_int_distribution<long long> u(-range, range);
    return {u(rng), u(rng), u(rng)};
}

// |v|² in 128 bits. Used by: the references of the exact-branch section.
i128 norm2(const Offset& v) { return i128(v[0]) * v[0] + i128(v[1]) * v[1] + i128(v[2]) * v[2]; }

// Cofactor of lift i in D = det [1 p |p|²] over five points: (-1)^i times the 4x4 minor of [1 p] without row i.
i128 lift_cofactor(const Offset* p, int i) {
    Offset q[4];
    for (int j = 0, k = 0; j < 5; ++j)
        if (j != i) q[k++] = p[j];
    const i128 minor = det(ep::minus(q[1], q[0]), ep::minus(q[2], q[0]), ep::minus(q[3], q[0]));
    return i % 2 ? -minor : minor;
}

// Reference in-sphere with the tie rule, for offsets below 2^30: the sign of D = sum lift_i cofactor_i, the lifts split
// at 2^32 so each partial sum fits in 128 bits; a zero D (*tie) takes the first non-zero cofactor by increasing id.
bool reference_with_ties(const Offset* p, const int* id, bool* tie = nullptr) {
    const i128 mask = (i128(1) << 32) - 1;
    i128 cofactor[5], high = 0, low = 0;
    for (int i = 0; i < 5; ++i) {
        const i128 lift = norm2(ep::minus(p[i], p[0]));
        cofactor[i] = lift_cofactor(p, i);
        high += (lift >> 32) * cofactor[i];
        low += (lift & mask) * cofactor[i];
    }
    high += low >> 32;  // rounds down, so D = high 2^32 + (low & mask)
    int d = high != 0 ? sign(high) : sign(low & mask);
    if (tie) *tie = d == 0;
    int order[5] = {0, 1, 2, 3, 4};
    std::sort(order, order + 5, [&](int u, int v) { return id[u] < id[v]; });
    for (int r = 0; r < 5 && d == 0; ++r) d = sign(cofactor[order[r]]);
    return d * sign(cofactor[4]) < 0;
}

// Brute-force tie rule for coordinates within ±4: the lifts really perturbed, lift_i 2^90 + 2^(90 - 18 rank_i) with
// rank 1..5 by id, so D is never zero and lower ids dominate (cofactors stay below 2^15). Inside as above.
bool brute_in_sphere(const Offset* p, const int* id) {
    i128 d = 0;
    for (int i = 0; i < 5; ++i) {
        int rank = 1;
        for (int j = 0; j < 5; ++j) rank += id[j] < id[i];
        d += (norm2(ep::minus(p[i], p[0])) * (i128(1) << 90) + (i128(1) << (90 - 18 * rank))) * lift_cofactor(p, i);
    }
    return sign(d) * sign(lift_cofactor(p, 4)) < 0;
}

// The k-th of the 48 signed permutations of v: all on one sphere about the origin.
Offset signed_permutation(const Offset& v, int k) {
    static const int axes[6][3] = {{0, 1, 2}, {1, 0, 2}, {0, 2, 1}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const int* a = axes[k / 8];
    return {k & 1 ? -v[a[0]] : v[a[0]], k & 2 ? -v[a[1]] : v[a[1]], k & 4 ? -v[a[2]] : v[a[2]]};
}

// Five distinct particle ids in random order. Used by: the exact-branch section.
void random_ids(std::mt19937_64& rng, int* id) {
    const int base[5] = {3, 17, 42, 256, 999};
    std::copy(base, base + 5, id);
    std::shuffle(id, id + 5, rng);
}

// The count points p times factor, axes rolled by roll, shifted by shift: every in-sphere answer is unchanged.
void transform(Offset* p, int count, long long factor, int roll, const Offset& shift) {
    for (int k = 0; k < count; ++k) {
        const Offset q = p[k];
        for (int a = 0; a < 3; ++a) p[k][(a + roll) % 3] = q[a] * factor + shift[(a + roll) % 3];
    }
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    Check check;
    std::mt19937_64 rng(5);

    // Periodic offsets on the 2^30 grid.
    const ep::i64 period = ep::period;
    check.expect(ep::snap(0.5, 1.0) == period / 2 && ep::snap(0.0, 1.0) == 0 && ep::snap(1.0, 2.0) == period / 2 &&
                     ep::snap(3.0 * 0.75, 3.0) == 3 * period / 4,
                 "snap maps the box [0, box) onto [0, 2^30) for any box");
    {  // a position k * step snaps back to k, whatever the mantissa of the step
        std::mt19937_64 rng(22);
        std::uniform_real_distribution<double> mantissa(1.0, 2.0);
        std::uniform_int_distribution<int> exponent(-40, 40);
        long long moved = 0, tried = 0;
        for (int b = 0; b < 200; ++b) {
            const double side = std::ldexp(mantissa(rng), exponent(rng));
            const ep::Box box(side);
            std::uniform_int_distribution<int> grid(0, static_cast<int>(box.period[0]) - 1);
            for (int i = 0; i < 20000; ++i) {
                const int k = grid(rng);
                moved += ep::snap(k * box.step, box, 0) != k;
                ++tried;
            }
        }
        check.expect(moved == 0, "snapping k * step gives k back in boxes of any side (" + std::to_string(moved) + " of " +
                                     std::to_string(tried) + " move)");
    }
    check.expect(ep::snap(2.0, 2.0) == 0 && ep::snap(-0.5 / ep::scale, 1.0) == period - 1,
                 "snap wraps positions on or just outside the box edge");
    check.expect(ep::delta(0, period - 1) == -1 && ep::delta(period - 1, 0) == 1 && ep::delta(5, 9) == 4,
                 "delta takes the nearest periodic image");

    // Boxes of three sides: one step per axis (longest side / 2³⁰), each side whole steps; a cube snaps as before.
    {
        const ep::Box slab(2, 2, 0.0625), odd(1, 2, 3), cube(3.0);
        check.expect(slab.period[0] == period && slab.period[2] == period / 32 && slab.side[2] == 0.0625 &&
                         slab.step == 2 / ep::scale,
                     "a 2 x 2 x 1/16 slab: 2^30, 2^30, 2^25 steps of one length, sides exact");
        check.expect(odd.period[0] == 357913941 && odd.period[1] == 715827883 && odd.period[2] == period &&
                         std::abs(odd.side[0] - 1) < 2e-9 && odd.side[2] == 3 && odd.step == 3 / ep::scale,
                     "a 1 x 2 x 3 box: sides rounded to whole steps of 3 / 2^30");
        bool same = cube.cubic() && !odd.cubic();
        std::uniform_real_distribution<double> in_cube(-0.1, 3.1);
        for (int i = 0; i < 10000; ++i) {
            const double x = in_cube(rng);
            for (int a = 0; a < 3; ++a) same = same && ep::snap(x, cube, a) == ep::snap(x, 3.0);
        }
        check.expect(same, "a cubic Box snaps as the cube's snap");
        bool wraps = true;
        for (int a = 0; a < 3; ++a) {
            const ep::i64 p = odd.period[a];
            wraps = wraps && ep::snap(odd.side[a], odd, a) == 0 && ep::snap(-0.5 * odd.step, odd, a) == p - 1 &&
                    ep::snap(5.5 * odd.step, odd, a) == 5 && ep::snap(odd.side[a] + 5.5 * odd.step, odd, a) == 5 &&
                    ep::delta(0, p - 1, p) == -1 && ep::delta(p - 1, 0, p) == 1;
        }
        check.expect(wraps, "per axis: snap wraps at the (rounded) side, delta at its period");
        bool exact = true;
        for (int i = 0; i < 10000; ++i)
            for (int a = 0; a < 3; ++a) {
                const int k = static_cast<int>(rng() % odd.period[a]);
                exact = exact && ep::snap(k * odd.step, odd, a) == k;
            }
        check.expect(exact, "a 1 x 2 x 3 box: grid positions snap to themselves");
    }

    // Orientation equals the exact determinant's sign, also for nearly coplanar large points the filter cannot decide.
    int wrong = 0, coplanar = 0;
    for (int i = 0; i < 20000; ++i) {
        const Offset a = random_offset(rng, 1 << 29), b = random_offset(rng, 1 << 29);
        Offset c = random_offset(rng, 1 << 29);
        if (i % 2) {
            const Offset s = random_offset(rng, 1);
            for (int k = 0; k < 3; ++k) c[k] = a[k] + b[k] + (i % 4 == 1 ? 0 : s[k]);
        }
        const int o = ep::orient(a, b, c);
        wrong += o != sign(det(a, b, c));
        coplanar += o == 0;
    }
    check.expect(wrong == 0, "orient equals the exact sign (" + std::to_string(coplanar) + " of 20000 coplanar)");

    // In-sphere equals the circumcentre reference wherever that is not a tie.
    wrong = 0;
    int ties = 0;
    for (int i = 0; i < 20000; ++i) {
        const long long range = i % 2 ? 8 : 1000;
        Offset p[5];
        for (auto& q : p) q = random_offset(rng, range);
        if (ep::orient(ep::minus(p[1], p[0]), ep::minus(p[2], p[0]), ep::minus(p[3], p[0])) == 0) continue;
        const int id[5] = {0, 1, 2, 3, 4};
        const int reference = reference_in_sphere(p);
        if (reference == 0) {
            ++ties;
            continue;
        }
        wrong += ep::in_sphere(p, id) != (reference > 0);
    }
    check.expect(wrong == 0, "in_sphere equals the reference off ties (" + std::to_string(ties) + " ties skipped)");

    // Large coordinates: one grid step inside or outside a sphere of radius 2^28.
    {
        const ep::i64 r = ep::i64(1) << 28;
        const int id[5] = {0, 1, 2, 3, 4};
        Offset p[5] = {{r, 0, 0}, {-r, 0, 0}, {0, r, 0}, {0, 0, r}, {0, -r + 1, 0}};
        const bool inside = ep::in_sphere(p, id);
        p[4] = {0, -r - 1, 0};
        const bool outside = !ep::in_sphere(p, id);
        check.expect(inside && outside, "in_sphere resolves one grid step at radius 2^28");
    }

    // Power-of-two lattice offsets: scaling by 2^23 must give the answers of the unscaled offsets.
    {
        int mismatch = 0;
        const Offset base[] = {{3, 0, 0}, {-3, 0, 0}, {0, 3, 0}, {0, 0, 3}, {1, 2, 2}, {2, 2, 2}, {0, -3, 0}};
        const int id[5] = {7, 2, 9, 1, 4};
        for (int e_idx = 4; e_idx < 7; ++e_idx) {
            const Offset small_p[5] = {base[0], base[1], base[2], base[3], base[e_idx]};
            Offset large_p[5];
            for (int k = 0; k < 5; ++k)
                large_p[k] = {small_p[k][0] << 23, small_p[k][1] << 23, small_p[k][2] << 23};
            mismatch += ep::in_sphere(small_p, id) != ep::in_sphere(large_p, id);
        }
        check.expect(mismatch == 0, "in_sphere on lattice offsets scaled by 2^23 matches the unscaled offsets");
    }

    // Ties: for five cospherical points the answer must not depend on corner order, and abc with d, e on opposite sides
    // is locally Delaunay from both sides alike.
    int order_dependent = 0, one_sided = 0, cospherical = 0;
    const Offset sphere[] = {{3, 0, 0}, {-3, 0, 0}, {0, 3, 0}, {0, -3, 0}, {0, 0, 3}, {0, 0, -3}, {1, 2, 2},
                             {-1, 2, 2}, {1, -2, 2}, {1, 2, -2}, {2, 1, -2}, {-2, -2, 1}, {2, -1, 2}};
    const int count = static_cast<int>(std::size(sphere));
    for (int i = 0; i < 5000; ++i) {
        int pick[5];
        for (int k = 0; k < 5; ++k) {
            bool fresh;
            do {
                pick[k] = static_cast<int>(rng() % count);
                fresh = std::find(pick, pick + k, pick[k]) == pick + k;
            } while (!fresh);
        }
        Offset p[5];
        int id[5];
        for (int k = 0; k < 5; ++k) {
            p[k] = sphere[pick[k]];
            id[k] = pick[k];
        }
        const Offset ab = ep::minus(p[1], p[0]), ac = ep::minus(p[2], p[0]);
        const int side_d = ep::orient(ab, ac, ep::minus(p[3], p[0])), side_e = ep::orient(ab, ac, ep::minus(p[4], p[0]));
        if (side_d == 0 || side_e == 0) continue;
        ++cospherical;
        const bool answer = ep::in_sphere(p, id);
        // Same tetrahedron, corners rotated.
        const Offset rotated[5] = {p[1], p[2], p[3], p[0], p[4]};
        const int rotated_id[5] = {id[1], id[2], id[3], id[0], id[4]};
        order_dependent += ep::in_sphere(rotated, rotated_id) != answer;
        if (side_d != side_e) {
            const Offset other[5] = {p[0], p[1], p[2], p[4], p[3]};
            const int other_id[5] = {id[0], id[1], id[2], id[4], id[3]};
            one_sided += ep::in_sphere(other, other_id) != answer;
        }
    }
    check.expect(order_dependent == 0, "ties do not depend on the corner order (" + std::to_string(cospherical) +
                                           " cospherical sets)");
    check.expect(one_sided == 0, "ties agree on both sides of a shared triangle");

    // The exact branch of in_sphere (the filter cannot decide). First the references on an obvious case: a point well
    // inside and one well outside a fat tetrahedron, in both orientations.
    {
        const int id[5] = {0, 1, 2, 3, 4};
        const Offset in[5] = {{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}, {1, 1, 1}};
        const Offset out[5] = {in[0], in[1], in[2], in[3], {4, 4, 4}};
        const Offset mirrored_in[5] = {in[0], in[2], in[1], in[3], in[4]};
        const Offset mirrored_out[5] = {in[0], in[2], in[1], in[3], out[4]};
        bool ok = true;
        for (const Offset* p : {in, mirrored_in})
            ok = ok && ep::in_sphere(p, id) && reference_with_ties(p, id) && brute_in_sphere(p, id);
        for (const Offset* p : {out, mirrored_out})
            ok = ok && !ep::in_sphere(p, id) && !reference_with_ties(p, id) && !brute_in_sphere(p, id);
        check.expect(ok, "in_sphere and both references agree on a point well inside and one well outside");
    }

    // Exactly cospherical sets (D = 0): the answer is the tie rule's, checked by really perturbed lifts on the small
    // set and by the reference on its multiples, by powers of two (a common factor) and by odd factors.
    {
        const Offset cube[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
        const long long factors[] = {1, 1LL << 9, 1LL << 26, 341, 341LL << 16, 44739243};
        int sets = 0, not_tie = 0, reference_wrong = 0, wrong_small = 0, wrong_multiple = 0;
        for (int i = 0; i < 6000; ++i) {
            const Offset* from = i % 2 ? cube : sphere;
            const int size = i % 2 ? 8 : count;
            Offset p[5];
            int pick[5], id[5];
            for (int k = 0; k < 5; ++k) {
                do pick[k] = static_cast<int>(rng() % size);
                while (std::find(pick, pick + k, pick[k]) != pick + k);
                p[k] = from[pick[k]];
            }
            if (lift_cofactor(p, 4) == 0) continue;  // a flat tetrahedron
            random_ids(rng, id);
            ++sets;
            bool tie;
            const bool brute = brute_in_sphere(p, id);
            reference_wrong += reference_with_ties(p, id, &tie) != brute;
            not_tie += !tie;
            wrong_small += ep::in_sphere(p, id) != brute;
            for (const long long factor : factors) {
                Offset q[5];
                std::copy(p, p + 5, q);
                transform(q, 5, factor, i % 3, random_offset(rng, 1 << 26));
                reference_wrong += reference_with_ties(q, id) != brute;
                wrong_multiple += ep::in_sphere(q, id) != brute;
            }
        }
        check.expect(sets > 1000 && not_tie == 0 && reference_wrong == 0,
                     "the reference tie rule equals really perturbed lifts (" + std::to_string(sets) +
                         " cospherical sets)");
        check.expect(wrong_small == 0, "in_sphere on exactly cospherical small sets equals the perturbed lifts");
        check.expect(wrong_multiple == 0, "in_sphere on their multiples up to 2^27 steps equals the perturbed lifts");
    }

    // Large spheres with a grid centre: five of the 48 signed permutations of one offset are exactly cospherical (tie);
    // the fifth moved by one step is not, and its side is the sign of |e - centre|² - radius².
    {
        std::uniform_int_distribution<long long> coordinate(1, 1LL << 27);
        int ties = 0, not_tie = 0, wrong_tie = 0, wrong_step = 0, reference_wrong = 0, inside = 0, outside = 0;
        for (int i = 0; i < 4000; ++i) {
            const Offset v = {coordinate(rng), coordinate(rng), coordinate(rng)}, centre = random_offset(rng, 1 << 26);
            Offset p[5];
            int pick[5], id[5];
            for (int k = 0; k < 5; ++k) {
                do pick[k] = static_cast<int>(rng() % 48);
                while (std::find(pick, pick + k, pick[k]) != pick + k);
                p[k] = signed_permutation(v, pick[k]);
            }
            transform(p, 5, 1, 0, centre);
            if (lift_cofactor(p, 4) == 0) continue;
            random_ids(rng, id);
            bool tie;
            const bool expected = reference_with_ties(p, id, &tie);
            ++ties;
            not_tie += !tie;
            wrong_tie += ep::in_sphere(p, id) != expected;
            p[4][i % 3] += i % 2 ? 1 : -1;
            const i128 power = norm2(ep::minus(p[4], centre)) - norm2(v);
            (power < 0 ? inside : outside) += 1;
            reference_wrong += power == 0 || reference_with_ties(p, id) != (power < 0);
            wrong_step += ep::in_sphere(p, id) != (power < 0);
        }
        check.expect(ties > 1000 && not_tie == 0 && wrong_tie == 0,
                     "in_sphere on exactly cospherical sets at radius 2^27 follows the tie rule (" +
                         std::to_string(ties) + " sets)");
        check.expect(reference_wrong == 0 && wrong_step == 0 && inside > 500 && outside > 500,
                     "in_sphere one step off those spheres equals the side from the centre (" + std::to_string(inside) +
                         " inside, " + std::to_string(outside) + " outside)");
    }

    // Slivers the filter cannot decide: three points of a circle of radius about 2^26 in a plane, a fourth circle point
    // lifted by h, and e a circle point lifted by t. The sphere's centre is on the grid (h even) and e's power is
    // t (t - h): inside for 0 < t < h, outside beyond, exactly on the sphere at t = 0 and t = h.
    {
        int wrong = 0, wrong_on = 0, reference_wrong = 0, off_sphere = 0, inside = 0, outside = 0, on = 0;
        for (int i = 0; i < 20000; ++i) {
            const int shift_bits = i % 3;  // a common power of two, divided out by the exact branch
            std::uniform_int_distribution<long long> coordinate((1LL << 26) >> shift_bits, (1LL << 27) >> shift_bits);
            const Offset v = {coordinate(rng), coordinate(rng), 0};
            const long long h = 2 * (1 + static_cast<long long>(rng() % 4));
            const long long t = static_cast<long long>(rng() % (h + 7)) - 3;
            int pick[5];
            for (int k = 0; k < 5; ++k) {  // circle points: 4 distinct for the tetrahedron, any for e
                do pick[k] = static_cast<int>(rng() % 8);
                while (k < 4 && std::find(pick, pick + k, pick[k]) != pick + k);
            }
            Offset p[5];
            for (int k = 0; k < 5; ++k) p[k] = signed_permutation(v, (pick[k] & 4) * 2 + (pick[k] & 3));
            p[3][2] = h;
            p[4][2] = t;
            bool distinct = v[0] != v[1];
            for (int k = 0; k < 4; ++k)
                distinct = distinct && (p[k][0] != p[4][0] || p[k][1] != p[4][1] || p[k][2] != t);
            if (!distinct) continue;
            std::shuffle(p, p + 4, rng);
            Offset centre[1] = {{0, 0, h / 2}};
            const Offset shift = random_offset(rng, 1 << 26);
            transform(p, 5, 1LL << shift_bits, (i / 3) % 3, shift);
            transform(centre, 1, 1LL << shift_bits, (i / 3) % 3, shift);
            const i128 radius2 = (norm2(v) + (h / 2) * (h / 2)) << (2 * shift_bits);
            for (int k = 0; k < 4; ++k) off_sphere += norm2(ep::minus(p[k], centre[0])) != radius2;
            const i128 power = norm2(ep::minus(p[4], centre[0])) - radius2;
            int id[5];
            random_ids(rng, id);
            bool tie;
            const bool reference = reference_with_ties(p, id, &tie);
            reference_wrong += tie != (power == 0) || (power != 0 && reference != (power < 0));
            const bool answer = ep::in_sphere(p, id);
            if (power == 0) {
                ++on;
                wrong_on += answer != reference;
            } else {
                (power < 0 ? inside : outside) += 1;
                wrong += answer != (power < 0);
            }
        }
        check.expect(off_sphere == 0 && reference_wrong == 0,
                     "sliver sets: corners on the sphere, reference and centre agree");
        check.expect(wrong == 0 && inside > 2000 && outside > 2000,
                     "in_sphere on slivers a few steps off the sphere equals the side from the centre (" +
                         std::to_string(inside) + " inside, " + std::to_string(outside) + " outside)");
        check.expect(wrong_on == 0 && on > 1000,
                     "in_sphere on slivers exactly on the sphere follows the tie rule (" + std::to_string(on) +
                         " sets)");
    }

    // Non-ties of small offsets the filter cannot decide: below 2^10 (times a power of two) with a.b = ±1 and c one or
    // two lattice planes off the plane of 0, a, b, so |D| = 2 |det(a, b, c)| <= 4, below the filter's bound near 10.
    // By Thales e = a + b is on the sphere of 0, a, b, c only for a.b = 0, and inside exactly for a.b < 0.
    {
        std::uniform_int_distribution<long long> component(180, 511);
        auto signed_component = [&] { return rng() % 2 ? component(rng) : -component(rng); };
        int sets = 0, wrong = 0, reference_wrong = 0, inside = 0;
        for (int tries = 0; tries < 4000000 && sets < 40; ++tries) {
            const Offset a = {signed_component(), signed_component(), signed_component()};
            Offset b = {signed_component(), signed_component(), 0}, c = {0, 0, 0};
            const long long dot = tries % 2 ? 1 : -1, rest = dot - a[0] * b[0] - a[1] * b[1];
            b[2] = rest / a[2];
            if (rest % a[2] != 0 || std::abs(b[2]) < 180 || std::abs(b[2]) > 511) continue;
            const long long n[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
            if (n[2] == 0) continue;
            bool found = false;  // c with det(a, b, c) = n.c = ±1 or ±2 and every component of size 600 to 1023
            for (long long c0 = 600; c0 < 1024 && !found; ++c0)
                for (long long c1 = -1023; c1 < 1024 && !found; ++c1) {
                    if (std::abs(c1) < 600) continue;
                    const long long partial = n[0] * c0 + n[1] * c1, nearest = -partial / n[2];
                    for (long long c2 = nearest - 1; c2 <= nearest + 1 && !found; ++c2) {
                        const long long volume = partial + n[2] * c2;
                        found = volume != 0 && std::abs(volume) <= 2 && std::abs(c2) >= 600 && std::abs(c2) < 1024;
                        if (found) c = {c0, c1, c2};
                    }
                }
            if (!found) continue;
            Offset p[5] = {{0, 0, 0}, a, b, c, {a[0] + b[0], a[1] + b[1], a[2] + b[2]}};
            std::shuffle(p + 1, p + 4, rng);
            transform(p, 5, 1LL << (sets % 18), sets % 3, random_offset(rng, 1 << 26));
            int id[5];
            random_ids(rng, id);
            bool tie;
            reference_wrong += reference_with_ties(p, id, &tie) != (dot < 0) || tie;
            wrong += ep::in_sphere(p, id) != (dot < 0);
            inside += dot < 0;
            ++sets;
        }
        check.expect(sets == 40 && reference_wrong == 0 && inside > 5 && inside < 35,
                     "nearly flat, nearly cospherical sets below 2^10: found, and the reference agrees with Thales");
        check.expect(wrong == 0, "in_sphere decides them exactly (" + std::to_string(inside) + " of " +
                                     std::to_string(sets) + " inside)");
    }

    // Particle predicates take the nearest image: a tetrahedron across the periodic boundary keeps its orientation.
    {
        ep::Points<Kokkos::HostSpace> point("point", 5);
        const double x[5][3] = {{0.999, 0.5, 0.5}, {0.001, 0.5, 0.5}, {0.999, 0.502, 0.5}, {0.999, 0.5, 0.502},
                                {0.0005, 0.501, 0.501}};
        for (int i = 0; i < 5; ++i)
            for (int a = 0; a < 3; ++a) point(i, a) = ep::snap(x[i][a], 1.0);
        const int tet[4] = {0, 1, 2, 3}, flipped[4] = {0, 1, 3, 2};
        check.expect(ep::orient(point, tet) == 1 && ep::orient(point, flipped) == -1,
                     "orient on particles across the periodic boundary");
        check.expect(ep::in_sphere(point, tet, 4), "in_sphere on particles across the periodic boundary");

        // Across the thin side of a slab (z period 2²⁵ steps), axes rolled (y, z, x) with x across the boundary: same signs
        // as the copy shifted by half the slab.
        const ep::Box slab(2, 2, 0.0625);
        ep::Points<Kokkos::HostSpace> thin("thin", 5, slab), inside("inside", 5, slab);
        for (int i = 0; i < 5; ++i) {
            const double z = x[i][0] < 0.5 ? x[i][0] : slab.side[2] - (1 - x[i][0]);
            const double q[3] = {1.0 + x[i][1] - 0.5, 1.0 + x[i][2] - 0.5, z};
            for (int a = 0; a < 3; ++a) {
                thin(i, a) = ep::snap(q[a], slab, a);
                inside(i, a) = ep::snap(a == 2 ? std::fmod(q[a] + 0.5 * slab.side[2], slab.side[2]) : q[a], slab, a);
            }
        }
        check.expect(ep::orient(thin, tet) == 1 && ep::orient(inside, tet) == 1 && ep::in_sphere(thin, tet, 4) &&
                         ep::in_sphere(inside, tet, 4),
                     "orient and in_sphere across the thin side of a slab (nearest image per axis)");
    }
    return check.failed() != 0;
}
